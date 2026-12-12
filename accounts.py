"""Account identity and report ownership. No email delivery or reset service yet."""
import re
import secrets
import hashlib
import time
from werkzeug.security import generate_password_hash, check_password_hash
from storage import DuplicateRecord

class AccountError(Exception):
    pass

class Accounts:
    def __init__(self, store):
        self.store = store
        with store.write_lock, store.connect() as db:
            db.execute('CREATE TABLE IF NOT EXISTS accounts (id TEXT PRIMARY KEY, username TEXT UNIQUE NOT NULL, password_hash TEXT NOT NULL)')
            db.execute('CREATE TABLE IF NOT EXISTS account_sessions (token_hash TEXT PRIMARY KEY, owner TEXT NOT NULL, expires BIGINT NOT NULL)')
            db.execute('CREATE INDEX IF NOT EXISTS session_expiry ON account_sessions(expires)')
            db.execute('CREATE TABLE IF NOT EXISTS auth_limits (bucket TEXT PRIMARY KEY, hits INTEGER NOT NULL, expires BIGINT NOT NULL)')
            db.execute('CREATE INDEX IF NOT EXISTS auth_limit_expiry ON auth_limits(expires)')
            db.execute('DELETE FROM account_sessions WHERE expires<=?', (int(time.time()),))
            db.execute('DELETE FROM auth_limits WHERE expires<=?', (int(time.time()),))
        self.dummy = generate_password_hash(secrets.token_urlsafe(32))
    def register(self, username, password, guest_owner=None):
        username = username.strip().lower()
        if not re.fullmatch(r'[a-z0-9_]{3,32}', username):
            raise AccountError('Use 3–32 letters, numbers or underscores for your username.')
        if not 12 <= len(password) <= 128:
            raise AccountError('Use a password between 12 and 128 characters.')
        uid = 'account:' + secrets.token_urlsafe(24)
        hashed = generate_password_hash(password)
        try:
            with self.store.write_lock, self.store.connect() as db:
                db.execute('INSERT INTO accounts(id,username,password_hash) VALUES(?,?,?)',(uid,username,hashed))
                if guest_owner and not guest_owner.startswith('account:'):
                    db.execute('UPDATE reports SET owner=? WHERE owner=?',(uid,guest_owner))
        except DuplicateRecord:
            raise AccountError('Could not create that account. Choose a different username.') from None
        return uid
    def authenticate(self, username, password):
        if len(username)>32 or len(password)>128:
            raise AccountError('Invalid username or password.')
        with self.store.connect() as db:
            row=db.execute('SELECT id,password_hash FROM accounts WHERE username=?',(username.strip().lower(),)).fetchone()
        valid=check_password_hash(row['password_hash'] if row else self.dummy,password)
        if not row or not valid:
            raise AccountError('Invalid username or password.')
        return row['id']
    @staticmethod
    def digest(token):
        return hashlib.sha256(token.encode()).hexdigest()

    def start_session(self, owner):
        token=secrets.token_urlsafe(32)
        with self.store.write_lock, self.store.connect() as db:
            db.execute('INSERT INTO account_sessions(token_hash,owner,expires) VALUES(?,?,?)',
                       (self.digest(token),owner,int(time.time())+8*3600))
        return token

    def session_valid(self, token, owner):
        if not isinstance(token,str) or not token or len(token)>128:
            return False
        with self.store.connect() as db:
            row=db.execute('SELECT owner FROM account_sessions WHERE token_hash=? AND owner=? AND expires>?',
                           (self.digest(token),owner,int(time.time()))).fetchone()
        return bool(row)

    def revoke_session(self, token):
        if isinstance(token,str) and token and len(token)<=128:
            with self.store.write_lock, self.store.connect() as db:
                db.execute('DELETE FROM account_sessions WHERE token_hash=?',(self.digest(token),))

    def allow_attempt(self, bucket, limit, window=900):
        now=int(time.time())
        # Atomic upsert across workers, with a bounded fixed window.
        with self.store.write_lock, self.store.connect() as db:
            row=db.execute('INSERT INTO auth_limits(bucket,hits,expires) VALUES(?,?,?) '
                'ON CONFLICT(bucket) DO UPDATE SET hits=CASE WHEN auth_limits.expires<=? THEN 1 ELSE auth_limits.hits+1 END, '
                'expires=CASE WHEN auth_limits.expires<=? THEN ? ELSE auth_limits.expires END RETURNING hits',
                (self.digest(bucket),1,now+window,now,now,now+window)).fetchone()
        return row['hits']<=limit

    def reports(self, owner):
        import time
        from payments import TTL
        with self.store.connect() as db:
            return [dict(r) for r in db.execute('SELECT id,created,payment_id FROM reports WHERE owner=? AND (created>=? OR order_id IS NOT NULL OR payment_id IS NOT NULL) ORDER BY created DESC',(owner,int(time.time())-TTL)).fetchall()]
