"""Razorpay test-mode checkout. Credentials and pricing stay server-side."""
import hashlib, hmac, json, logging, sqlite3, secrets, time
from storage import Store, DuplicateRecord
import requests

AMOUNT = 9900
CURRENCY = 'INR'
TTL = 86400 * 7

class PaymentError(Exception):
    pass

class Payments:
    def __init__(self, path, key='', secret='', database_url=None):
        self.path, self.key, self.secret = path, key, secret
        self.store = Store(path, database_url)
        self._write_lock = self.store.write_lock
        if key and not key.startswith('rzp_test_'):
            raise ValueError('Only Razorpay test keys are supported.')
        with self.db() as db:
            if not database_url:
                db.execute('PRAGMA journal_mode=WAL')
            db.execute('CREATE TABLE IF NOT EXISTS reports (id TEXT PRIMARY KEY, owner TEXT NOT NULL, result TEXT NOT NULL, created INTEGER NOT NULL, order_id TEXT UNIQUE, payment_id TEXT UNIQUE)')
            db.execute('CREATE INDEX IF NOT EXISTS report_expiry ON reports(created) WHERE payment_id IS NULL AND order_id IS NULL')
            db.execute('CREATE TABLE IF NOT EXISTS order_reservations (report_id TEXT PRIMARY KEY REFERENCES reports(id) ON DELETE CASCADE, created BIGINT NOT NULL)')
        self.prune_expired()
    def prune_expired(self):
        # Maintenance, not part of the latency-sensitive insert transaction.
        with self._write_lock, self.db() as db:
            db.execute('DELETE FROM reports WHERE created < ? AND payment_id IS NULL AND order_id IS NULL AND NOT EXISTS (SELECT 1 FROM order_reservations WHERE report_id=reports.id)', (int(time.time())-TTL,))
    @property
    def enabled(self):
        return bool(self.key and self.secret)
    def db(self):
        return self.store.connect()
    def save(self, owner, result):
        rid = secrets.token_urlsafe(24)
        payload = json.dumps(result)
        created = int(time.time())
        # Serialize short local writes instead of contending for SQLite's single writer.
        with self._write_lock, self.db() as db:
            db.execute('INSERT INTO reports(id,owner,result,created) VALUES(?,?,?,?)', (rid,owner,payload,created))
        return rid
    def get(self, rid, owner):
        with self.db() as db:
            row = db.execute('SELECT * FROM reports WHERE id=? AND owner=?',(rid,owner)).fetchone()
        if not row or (not row['payment_id'] and not row['order_id'] and row['created'] < time.time()-TTL): raise PaymentError('Report unavailable.')
        return dict(row)
    def api(self, method, path, **kwargs):
        if not self.enabled: raise PaymentError('Checkout is not configured.')
        operation = 'create_order' if method=='POST' and path=='orders' else 'lookup_payment'
        try:
            r = requests.request(method, 'https://api.razorpay.com/v1/'+path, auth=(self.key,self.secret), timeout=(3,10), **kwargs)
            r.raise_for_status()
            return r.json()
        except requests.HTTPError as exc:
            # Record only fixed categories and the HTTP status. Provider error
            # text may contain credentials or customer data; never log it.
            response = exc.response
            status = response.status_code if response is not None else 0
            details = ''
            if response is not None:
                try:
                    payload = response.json()
                    error = payload.get('error') if isinstance(payload,dict) else None
                    if isinstance(error,dict):
                        details = ' '.join(str(error.get(field,'')) for field in ('code','reason','description')).casefold()
                except ValueError:
                    pass
            if ('ip address' in details or 'ip_address' in details or 'whitelist' in details or 'allowlist' in details):
                category = 'ip_access_restriction'
            elif status in (401,403) or 'authentication' in details or 'invalid api key' in details or 'invalid key' in details:
                category = 'authentication_or_access'
            elif status == 429:
                category = 'rate_limit'
            elif status >= 500:
                category = 'provider_server_error'
            else:
                category = 'provider_rejection'
            logging.getLogger(__name__).warning('Razorpay API failure: operation=%s status=%d category=%s', operation, status, category)
            raise PaymentError('Payment provider unavailable.') from exc
        except (requests.RequestException, ValueError) as exc:
            category = 'timeout' if isinstance(exc,requests.Timeout) else 'transport_or_invalid_response'
            logging.getLogger(__name__).warning('Razorpay API failure: operation=%s category=%s', operation, category)
            raise PaymentError('Payment provider unavailable.') from exc
    def order(self, rid, owner):
        row = self.get(rid,owner)
        if row['payment_id']: raise PaymentError('Report already unlocked.')
        if row['order_id']: return row['order_id']
        if not self.enabled: raise PaymentError('Checkout is not configured.')
        # Claim the report before calling the external provider. No database
        # transaction is held during network I/O. An ambiguous provider failure
        # leaves the reservation in place for manual reconciliation.
        with self._write_lock, self.db() as db:
            current=db.execute('UPDATE reports SET owner=owner WHERE id=? AND owner=? RETURNING order_id,payment_id',(rid,owner)).fetchone()
            if not current: raise PaymentError('Report unavailable.')
            if current['payment_id']: raise PaymentError('Report already unlocked.')
            if current['order_id']: return current['order_id']
            claimed=db.execute('INSERT INTO order_reservations(report_id,created) VALUES(?,?) ON CONFLICT(report_id) DO NOTHING RETURNING report_id',(rid,int(time.time()))).fetchone()
            if not claimed: raise PaymentError('Checkout is being prepared or needs reconciliation. Do not start another payment.')
        order = self.api('POST','orders',json={'amount':AMOUNT,'currency':CURRENCY,'receipt':rid})
        if not isinstance(order.get('id'),str) or order.get('amount') != AMOUNT or order.get('currency') != CURRENCY:
            raise PaymentError('Invalid provider order.')
        with self._write_lock, self.db() as db:
            db.execute('UPDATE reports SET order_id=? WHERE id=? AND order_id IS NULL',(order['id'],rid))
            db.execute('DELETE FROM order_reservations WHERE report_id=?',(rid,))
        return self.get(rid,owner)['order_id']
    def recover(self,rid,owner):
        row=self.get(rid,owner)
        if row['payment_id']: return True
        if not self.enabled or not row['order_id']: return False
        response=self.api('GET','orders/'+row['order_id']+'/payments')
        if not isinstance(response,dict) or not isinstance(response.get('items'),list):
            raise PaymentError('Payment status unavailable.')
        for item in response['items']:
            if not isinstance(item,dict): continue
            if item.get('status')=='captured' and item.get('order_id')==row['order_id']:
                return self.reconcile(row['order_id'],item.get('id'))
        return False

    def reconcile(self, order_id, payment_id):
        if not isinstance(order_id,str) or not isinstance(payment_id,str) or not payment_id.startswith('pay_') or not payment_id.isascii() or not payment_id[4:].isalnum():
            raise PaymentError('Invalid payment details.')
        with self.db() as db:
            row=db.execute('SELECT id,payment_id FROM reports WHERE order_id=?',(order_id,)).fetchone()
        if not row: return False
        if row['payment_id']==payment_id: return True
        if row['payment_id']: raise PaymentError('Report already unlocked.')
        self.capture_verified(row['id'],order_id,payment_id)
        return True

    def capture_verified(self,rid,order_id,payment_id):
        payment=self.api('GET','payments/'+payment_id)
        if any(payment.get(k)!=v for k,v in {'id':payment_id,'order_id':order_id,'amount':AMOUNT,'currency':CURRENCY,'status':'captured'}.items()):
            raise PaymentError('Payment has not been captured for this order.')
        try:
            with self._write_lock, self.db() as db:
                db.execute('UPDATE reports SET payment_id=? WHERE id=? AND order_id=? AND payment_id IS NULL',(payment_id,rid,order_id))
                row=db.execute('SELECT payment_id FROM reports WHERE id=?',(rid,)).fetchone()
                if not row or row['payment_id']!=payment_id: raise PaymentError('Report already unlocked or unavailable.')
        except DuplicateRecord as exc: raise PaymentError('Payment already used.') from exc

    def verify(self,rid,owner,order_id,payment_id,signature):
        row = self.get(rid,owner)
        if not self.enabled or not order_id or order_id != row['order_id'] or not isinstance(payment_id,str) or not payment_id.startswith('pay_') or not payment_id.isascii() or not payment_id[4:].isalnum() or not isinstance(signature,str) or not signature.isascii():
            raise PaymentError('Invalid payment details.')
        expected = hmac.new(self.secret.encode(),f'{row["order_id"]}|{payment_id}'.encode(),hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expected,signature): raise PaymentError('Invalid payment signature.')
        if row['payment_id'] == payment_id: return
        if row['payment_id']: raise PaymentError('Report already unlocked.')
        self.capture_verified(rid,order_id,payment_id)
