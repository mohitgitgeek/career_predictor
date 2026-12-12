import json, os, secrets, hmac
from dotenv import load_dotenv
from pathlib import Path
from flask import Flask, render_template, request, session, redirect, url_for, abort, jsonify
from model import CareerPredictor
from validators import validate_form
from payments import Payments, PaymentError, AMOUNT, CURRENCY
from accounts import Accounts, AccountError
from datetime import timedelta
from werkzeug.middleware.proxy_fix import ProxyFix

def create_app(config=None):
    load_dotenv(Path(__file__).resolve().parent / ".env", override=False)
    app = Flask(__name__, instance_relative_config=True)
    app.config.update(SECRET_KEY=os.environ.get('SECRET_KEY'), MAX_CONTENT_LENGTH=16384, SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE='Lax', SESSION_COOKIE_SECURE=os.environ.get('COOKIE_SECURE')=='1', PAYMENT_DB=os.environ.get('PAYMENT_DB') or os.path.join(app.instance_path,'payments.sqlite3'), RAZORPAY_KEY_ID=os.environ.get('RAZORPAY_KEY_ID',''), RAZORPAY_KEY_SECRET=os.environ.get('RAZORPAY_KEY_SECRET',''))
    app.config.update(DATABASE_URL=os.environ.get('DATABASE_URL'), CLOUD_MODE=os.environ.get('CLOUD_MODE')=='1', PERMANENT_SESSION_LIFETIME=timedelta(hours=8))
    app.config['RAZORPAY_WEBHOOK_SECRET']=os.environ.get('RAZORPAY_WEBHOOK_SECRET','')
    app.config['TRUSTED_PROXY_HOPS']=int(os.environ.get('TRUSTED_PROXY_HOPS','0'))
    app.config['BETA_ACCESS_TOKEN']=os.environ.get('BETA_ACCESS_TOKEN','')
    if config: app.config.update(config)
    if app.config['CLOUD_MODE'] and len(app.config['BETA_ACCESS_TOKEN'])<32:
        raise ValueError('Cloud beta requires a private access token of at least 32 characters.')
    hops=app.config['TRUSTED_PROXY_HOPS']
    if not isinstance(hops,int) or not 0<=hops<=3:
        raise ValueError('TRUSTED_PROXY_HOPS must be 0–3.')
    if hops:
        app.wsgi_app=ProxyFix(app.wsgi_app,x_for=hops,x_proto=hops)
    if app.config['CLOUD_MODE'] and (not app.config['DATABASE_URL'] or not app.config['SESSION_COOKIE_SECURE']):
        raise ValueError('Cloud mode requires PostgreSQL and secure cookies.')
    key, secret = app.config['RAZORPAY_KEY_ID'], app.config['RAZORPAY_KEY_SECRET']
    if bool(key) != bool(secret):
        raise ValueError('Configure both Razorpay credentials or neither.')
    if key or app.config['SESSION_COOKIE_SECURE']:
        if not isinstance(app.config['SECRET_KEY'], str) or len(app.config['SECRET_KEY'].strip()) < 32:
            raise ValueError('Configure a strong persistent SECRET_KEY before enabling checkout or HTTPS cookies.')
    if not app.config['SECRET_KEY']:
        app.config['SECRET_KEY'] = secrets.token_hex(32)
    os.makedirs(os.path.dirname(os.path.abspath(app.config['PAYMENT_DB'])),exist_ok=True)
    payments = Payments(app.config['PAYMENT_DB'],key,secret,app.config['DATABASE_URL'])
    accounts = Accounts(payments.store)
    predictor = CareerPredictor()
    app.extensions['career_payments']=payments
    def owner():
        if 'owner' not in session: session['owner']=secrets.token_urlsafe(24)
        return session['owner']
    def csrf():
        if 'csrf' not in session: session['csrf']=secrets.token_urlsafe(24)
        return session['csrf']
    def check_csrf():
        token=request.headers.get('X-CSRF-Token') or request.form.get('csrf','')
        if not hmac.compare_digest(csrf().encode(),token.encode()): abort(403)
    @app.before_request
    def beta_access():
        if not app.config['CLOUD_MODE'] or request.endpoint in ('health','static','razorpay_webhook'):
            return
        auth=request.authorization
        if auth and auth.type=='basic' and hmac.compare_digest((auth.password or '').encode(),app.config['BETA_ACCESS_TOKEN'].encode()):
            return
        return 'Private beta. Ask the operator for access.',401,{'WWW-Authenticate':'Basic realm="Career Predictor beta", charset="UTF-8"'}

    @app.before_request
    def validate_account_session():
        if request.endpoint in ('static','health','razorpay_webhook'): return
        if session.get('account') and not accounts.session_valid(session.get('auth_token'),session['account']):
            session.clear()

    @app.after_request
    def headers(response):
        response.headers['X-Content-Type-Options']='nosniff'
        response.headers['X-Frame-Options']='DENY'
        response.headers['Referrer-Policy']='same-origin'
        response.headers['Permissions-Policy']='camera=(), microphone=(), geolocation=()'
        if app.config['SESSION_COOKIE_SECURE'] and request.is_secure:
            response.headers['Strict-Transport-Security']='max-age=31536000'
        if request.endpoint != 'static': response.headers['Cache-Control']='no-store'
        return response
    @app.route('/account/<mode>', methods=['GET','POST'])
    def account(mode):
        if mode not in ('register','login'): abort(404)
        if session.get('account'): return redirect(url_for('dashboard'))
        error=None
        if request.method=='POST':
            check_csrf()
            try:
                username=request.form.get('username','')
                password=request.form.get('password','')
                # Do not trust arbitrary forwarded IP headers. Proxy setup is explicit.
                address=request.remote_addr or 'unknown'
                ip_ok=accounts.allow_attempt('ip:'+address,30)
                user_ok=accounts.allow_attempt('user:'+username.strip().lower()[:128],10)
                if not (ip_ok and user_ok):
                    return render_template('account.html',mode=mode,error='Too many attempts. Please try again in 15 minutes.',csrf=csrf()),429,{'Retry-After':'900'}
                uid=accounts.register(username,password,session.get('owner')) if mode=='register' else accounts.authenticate(username,password)
                session.clear()
                session['auth_token']=accounts.start_session(uid)
                session['account']=uid
                session['owner']=uid
                session.permanent=True
                return redirect(url_for('dashboard'),code=303)
            except AccountError as exc:
                error=str(exc)
        return render_template('account.html',mode=mode,error=error,csrf=csrf()),400 if error else 200
    @app.route('/account/recovery',methods=['GET','POST'])
    def recovery():
        error=None
        code=None
        authenticated=bool(session.get('account'))
        if request.method=='POST':
            check_csrf()
            if not accounts.allow_attempt('recovery-ip:'+(request.remote_addr or 'unknown'),10):
                return render_template('privacy.html',mode='recovery',authenticated=authenticated,error='Too many attempts. Try again in 15 minutes.',csrf=csrf()),429
            try:
                if authenticated:
                    code=accounts.issue_recovery(owner(),request.form.get('password',''))
                else:
                    username=request.form.get('username','')
                    if not accounts.allow_attempt('recovery-user:'+username.strip().lower()[:128],5):
                        abort(429)
                    accounts.reset_password(username,request.form.get('code',''),request.form.get('password',''))
                    session.clear()
                    return redirect(url_for('account',mode='login'),code=303)
            except AccountError as exc: error=str(exc)
        return render_template('privacy.html',mode='recovery',authenticated=authenticated,error=error,code=code,csrf=csrf()),400 if error else 200

    @app.route('/account/delete',methods=['GET','POST'])
    def delete_account():
        if not session.get('account'): return redirect(url_for('account',mode='login'))
        error=None
        if request.method=='POST':
            check_csrf()
            if not accounts.allow_attempt('delete:'+owner(),5): abort(429)
            try:
                if request.form.get('confirm')!='DELETE': raise AccountError('Type DELETE to confirm.')
                accounts.delete_account(owner(),request.form.get('password',''))
                session.clear()
                return redirect(url_for('index'),code=303)
            except AccountError as exc: error=str(exc)
        return render_template('privacy.html',mode='delete',error=error,csrf=csrf()),400 if error else 200

    @app.post('/webhooks/razorpay')
    def razorpay_webhook():
        secret=app.config['RAZORPAY_WEBHOOK_SECRET']
        if not secret or not payments.enabled: abort(404)
        raw=request.get_data()
        signature=request.headers.get('X-Razorpay-Signature','')
        expected=hmac.new(secret.encode(),raw,'sha256').hexdigest()
        if not hmac.compare_digest(expected.encode(),signature.encode()): abort(403)
        payload=request.get_json(silent=True)
        if not isinstance(payload,dict): abort(400)
        if payload.get('event')!='payment.captured': return jsonify(ok=True)
        try:
            entity=payload['payload']['payment']['entity']
            if not isinstance(entity,dict): abort(400)
            payments.reconcile(entity.get('order_id'),entity.get('id'))
        except (KeyError,TypeError): abort(400)
        except PaymentError: return jsonify(error='Reconciliation incomplete'),503
        return jsonify(ok=True)

    @app.get('/dashboard')
    def dashboard():
        if not session.get('account'): return redirect(url_for('account',mode='login'))
        return render_template('dashboard.html',reports=accounts.reports(owner()),csrf=csrf())
    @app.post('/logout')
    def logout():
        check_csrf()
        accounts.revoke_session(session.get('auth_token'))
        session.clear()
        return redirect(url_for('index'),code=303)
    @app.get('/healthz')
    def health():
        try:
            with payments.db() as db: db.execute('SELECT 1').fetchone()
        except Exception:
            return jsonify(status='unavailable'),503
        return jsonify(status='ok')
    @app.get('/')
    def index():
        if session.get('account'): return redirect(url_for('dashboard'))
        csrf()
        return render_template('welcome.html')
    @app.get('/assessment')
    def assessment(): return render_template('index.html',csrf=csrf())
    @app.post('/predict')
    def predict():
        check_csrf()
        try: data=validate_form(request.form)
        except ValueError as e: return render_template('index.html',error=str(e),csrf=csrf(),submitted=request.form),400
        try: rid=payments.save(owner(),predictor.predict_career(**data))
        except Exception:
            app.logger.exception('Prediction failed')
            return render_template('index.html',error='Prediction unavailable. Please try again.',csrf=csrf(),submitted=request.form),500
        return redirect(url_for('report',rid=rid),code=303)
    @app.get('/report/<rid>')
    def report(rid):
        try: row=payments.get(rid,owner())
        except PaymentError: abort(404)
        result=json.loads(row['result']); premium=bool(row['payment_id'])
        if not premium:
            for field in ('skill_gaps','company_readiness','action_plan','alternative_companies'): result.pop(field,None)
        return render_template('result.html',result=result,premium=premium,checkout=payments.enabled,has_order=bool(row['order_id']),rid=rid,csrf=csrf())
    @app.post('/report/<rid>/order')
    def order(rid):
        check_csrf()
        try: oid=payments.order(rid,owner())
        except PaymentError as e: return jsonify(error=str(e)),400
        return jsonify(order_id=oid,key=payments.key,amount=AMOUNT,currency=CURRENCY)
    @app.post('/report/<rid>/recover-payment')
    def recover_payment(rid):
        check_csrf()
        try:
            row=payments.get(rid,owner())
        except PaymentError: abort(404)
        if row['payment_id']: return jsonify(ok=True)
        if not accounts.allow_attempt('payment-recovery:'+rid,10,300): abort(429)
        try: return jsonify(ok=payments.recover(rid,owner()))
        except PaymentError as exc: return jsonify(error=str(exc)),400

    @app.post('/report/<rid>/verify')
    def verify(rid):
        check_csrf(); data=request.get_json(silent=True)
        if not isinstance(data,dict): abort(400)
        try: payments.verify(rid,owner(),data.get('razorpay_order_id'),data.get('razorpay_payment_id'),data.get('razorpay_signature'))
        except PaymentError as e: return jsonify(error=str(e)),400
        return jsonify(ok=True)
    # Compile templates at startup, not in competing first-request threads.
    for template in ('welcome.html', 'index.html', 'result.html', 'account.html', 'dashboard.html', 'privacy.html'):
        app.jinja_env.get_template(template)
    @app.cli.command('prune-reports')
    def prune_reports():
        """Remove expired unpaid reports that have no outstanding order."""
        payments.prune_expired()
        import time
        with payments.store.write_lock, payments.store.connect() as db:
            db.execute('DELETE FROM account_sessions WHERE expires<=?', (int(time.time()),))
            db.execute('DELETE FROM auth_limits WHERE expires<=?', (int(time.time()),))
    return app

app=create_app()
if __name__=='__main__': app.run(debug=False)
