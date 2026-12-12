"""Razorpay test-mode checkout. Credentials and pricing stay server-side."""
import hashlib, hmac, json, sqlite3, secrets, time
from threading import Lock
from contextlib import contextmanager
import requests

AMOUNT = 9900
CURRENCY = 'INR'
TTL = 86400 * 7

class PaymentError(Exception):
    pass

class Payments:
    def __init__(self, path, key='', secret=''):
        self.path, self.key, self.secret = path, key, secret
        self._write_lock = Lock()
        if key and not key.startswith('rzp_test_'):
            raise ValueError('Only Razorpay test keys are supported.')
        with self.db() as db:
            db.execute('PRAGMA journal_mode=WAL')
            db.execute('CREATE TABLE IF NOT EXISTS reports (id TEXT PRIMARY KEY, owner TEXT NOT NULL, result TEXT NOT NULL, created INTEGER NOT NULL, order_id TEXT UNIQUE, payment_id TEXT UNIQUE)')
            db.execute('CREATE INDEX IF NOT EXISTS report_expiry ON reports(created) WHERE payment_id IS NULL AND order_id IS NULL')
        self.prune_expired()
    def prune_expired(self):
        # Maintenance, not part of the latency-sensitive insert transaction.
        with self._write_lock, self.db() as db:
            db.execute('DELETE FROM reports WHERE created < ? AND payment_id IS NULL AND order_id IS NULL', (int(time.time())-TTL,))
    @property
    def enabled(self):
        return bool(self.key and self.secret)
    @contextmanager
    def db(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            with db: yield db
        finally: db.close()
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
        try:
            r = requests.request(method, 'https://api.razorpay.com/v1/'+path, auth=(self.key,self.secret), timeout=(3,10), **kwargs)
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError) as exc:
            raise PaymentError('Payment provider unavailable.') from exc
    def order(self, rid, owner):
        row = self.get(rid,owner)
        if row['payment_id']: raise PaymentError('Report already unlocked.')
        if row['order_id']: return row['order_id']
        order = self.api('POST','orders',json={'amount':AMOUNT,'currency':CURRENCY,'receipt':rid})
        if not isinstance(order.get('id'),str) or order.get('amount') != AMOUNT or order.get('currency') != CURRENCY:
            raise PaymentError('Invalid provider order.')
        with self._write_lock, self.db() as db:
            db.execute('UPDATE reports SET order_id=? WHERE id=? AND order_id IS NULL',(order['id'],rid))
        return self.get(rid,owner)['order_id']
    def verify(self,rid,owner,order_id,payment_id,signature):
        row = self.get(rid,owner)
        if not self.enabled or not order_id or order_id != row['order_id'] or not isinstance(payment_id,str) or not payment_id.startswith('pay_') or not payment_id.isascii() or not payment_id[4:].isalnum() or not isinstance(signature,str) or not signature.isascii():
            raise PaymentError('Invalid payment details.')
        expected = hmac.new(self.secret.encode(),f'{row["order_id"]}|{payment_id}'.encode(),hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expected,signature): raise PaymentError('Invalid payment signature.')
        if row['payment_id'] == payment_id: return
        if row['payment_id']: raise PaymentError('Report already unlocked.')
        payment = self.api('GET','payments/'+payment_id)
        if any(payment.get(k) != v for k,v in {'id':payment_id,'order_id':order_id,'amount':AMOUNT,'currency':CURRENCY,'status':'captured'}.items()):
            raise PaymentError('Payment has not been captured for this order.')
        try:
            with self._write_lock, self.db() as db:
                db.execute('UPDATE reports SET payment_id=? WHERE id=? AND payment_id IS NULL',(payment_id,rid))
        except sqlite3.IntegrityError as exc: raise PaymentError('Payment already used.') from exc
        if self.get(rid,owner)['payment_id'] != payment_id: raise PaymentError('Report already unlocked.')
