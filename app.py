import json, os, secrets, hmac
from dotenv import load_dotenv
from pathlib import Path
from flask import Flask, render_template, request, session, redirect, url_for, abort, jsonify
from model import CareerPredictor
from validators import validate_form
from payments import Payments, PaymentError, AMOUNT, CURRENCY

def create_app(config=None):
    load_dotenv(Path(__file__).resolve().parent / ".env", override=False)
    app = Flask(__name__, instance_relative_config=True)
    app.config.update(SECRET_KEY=os.environ.get('SECRET_KEY'), MAX_CONTENT_LENGTH=16384, SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE='Lax', SESSION_COOKIE_SECURE=os.environ.get('COOKIE_SECURE')=='1', PAYMENT_DB=os.environ.get('PAYMENT_DB') or os.path.join(app.instance_path,'payments.sqlite3'), RAZORPAY_KEY_ID=os.environ.get('RAZORPAY_KEY_ID',''), RAZORPAY_KEY_SECRET=os.environ.get('RAZORPAY_KEY_SECRET',''))
    if config: app.config.update(config)
    key, secret = app.config['RAZORPAY_KEY_ID'], app.config['RAZORPAY_KEY_SECRET']
    if bool(key) != bool(secret):
        raise ValueError('Configure both Razorpay credentials or neither.')
    if key or app.config['SESSION_COOKIE_SECURE']:
        if not isinstance(app.config['SECRET_KEY'], str) or len(app.config['SECRET_KEY'].strip()) < 32:
            raise ValueError('Configure a strong persistent SECRET_KEY before enabling checkout or HTTPS cookies.')
    if not app.config['SECRET_KEY']:
        app.config['SECRET_KEY'] = secrets.token_hex(32)
    os.makedirs(os.path.dirname(os.path.abspath(app.config['PAYMENT_DB'])),exist_ok=True)
    payments = Payments(app.config['PAYMENT_DB'],key,secret)
    predictor = CareerPredictor()
    def owner():
        if 'owner' not in session: session['owner']=secrets.token_urlsafe(24)
        return session['owner']
    def csrf():
        if 'csrf' not in session: session['csrf']=secrets.token_urlsafe(24)
        return session['csrf']
    def check_csrf():
        token=request.headers.get('X-CSRF-Token') or request.form.get('csrf','')
        if not hmac.compare_digest(csrf().encode(),token.encode()): abort(403)
    @app.after_request
    def headers(response):
        response.headers['X-Content-Type-Options']='nosniff'
        response.headers['X-Frame-Options']='DENY'
        response.headers['Referrer-Policy']='same-origin'
        if request.endpoint != 'static': response.headers['Cache-Control']='no-store'
        return response
    @app.get('/healthz')
    def health():
        try:
            with payments.db() as db: db.execute('SELECT 1').fetchone()
        except Exception:
            return jsonify(status='unavailable'),503
        return jsonify(status='ok')
    @app.get('/')
    def index(): return render_template('index.html',csrf=csrf())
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
        return render_template('result.html',result=result,premium=premium,checkout=payments.enabled,rid=rid,csrf=csrf())
    @app.post('/report/<rid>/order')
    def order(rid):
        check_csrf()
        try: oid=payments.order(rid,owner())
        except PaymentError as e: return jsonify(error=str(e)),400
        return jsonify(order_id=oid,key=payments.key,amount=AMOUNT,currency=CURRENCY)
    @app.post('/report/<rid>/verify')
    def verify(rid):
        check_csrf(); data=request.get_json(silent=True)
        if not isinstance(data,dict): abort(400)
        try: payments.verify(rid,owner(),data.get('razorpay_order_id'),data.get('razorpay_payment_id'),data.get('razorpay_signature'))
        except PaymentError as e: return jsonify(error=str(e)),400
        return jsonify(ok=True)
    # Compile templates at startup, not in competing first-request threads.
    for template in ('index.html', 'result.html'):
        app.jinja_env.get_template(template)
    @app.cli.command('prune-reports')
    def prune_reports():
        """Remove expired unpaid reports that have no outstanding order."""
        payments.prune_expired()
    return app

app=create_app()
if __name__=='__main__': app.run(debug=False)
