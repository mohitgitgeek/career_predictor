"""Account identity and report ownership. No email delivery or reset service yet."""
import re
import secrets
from werkzeug.security import generate_password_hash, check_password_hash
from storage import DuplicateRecord

class AccountError(Exception):
    pass

class Accounts:
    def __init__(self, store):
        self.store = store
        with store.write_lock, store.connect() as db:
            db.execute('CREATE TABLE IF NOT EXISTS accounts (id TEXT PRIMARY KEY, username TEXT UNIQUE NOT NULL, password_hash TEXT NOT NULL)')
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
    def reports(self, owner):
        import time
        from payments import TTL
        with self.store.connect() as db:
            return [dict(r) for r in db.execute('SELECT id,created,payment_id FROM reports WHERE owner=? AND (created>=? OR order_id IS NOT NULL OR payment_id IS NOT NULL) ORDER BY created DESC',(owner,int(time.time())-TTL)).fetchall()]
