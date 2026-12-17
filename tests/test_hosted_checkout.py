import os,json,hmac,hashlib
import pytest
from app import create_app
from validators import FEATURES
from payments import AMOUNT

@pytest.mark.parametrize('backend',['sqlite','postgres'])
def test_checkout_recovery_and_webhook_gate(tmp_path,monkeypatch,backend):
    url=os.environ.get('TEST_DATABASE_URL') if backend=='postgres' else None
    if backend=='postgres' and not url: pytest.skip('Disposable PostgreSQL required')
    app=create_app({'TESTING':True,'SECRET_KEY':'s'*64,'PAYMENT_DB':str(tmp_path/'p.db'),
        'DATABASE_URL':url,'CLOUD_MODE':backend=='postgres','SESSION_COOKIE_SECURE':backend=='postgres',
        'BETA_ACCESS_TOKEN':'b'*48,'RAZORPAY_KEY_ID':'rzp_test_demo','RAZORPAY_KEY_SECRET':'test-secret','RAZORPAY_WEBHOOK_SECRET':'webhook-test'})
    p=app.extensions['career_payments']
    import secrets
    suffix=secrets.token_hex(8)
    oid='order_'+suffix; pid='pay_'+suffix
    payment=dict(id=pid,order_id=oid,amount=AMOUNT,currency='INR',status='captured')
    def api(method,path,**kwargs):
        if method=='POST': return dict(id=oid,amount=AMOUNT,currency='INR')
        if path.endswith('/payments'): return {'items':[payment]}
        return payment
    monkeypatch.setattr(p,'api',api)
    c=app.test_client()
    auth={'auth':('beta','b'*48),'base_url':'https://localhost'}
    c.get('/assessment',**auth)
    with c.session_transaction() as session: token=session['csrf']
    response=c.post('/predict',data=dict.fromkeys(FEATURES,'5')|{'csrf':token},**auth)
    assert response.status_code==303
    report=response.location
    assert c.post(report+'/order',headers={'X-CSRF-Token':token},**auth).json['amount']==9900
    assert b'Check previous payment' in c.get(report,**auth).data
    stranger=app.test_client()
    stranger.get('/assessment',**auth)
    with stranger.session_transaction() as s: other=s['csrf']
    assert stranger.post(report+'/recover-payment',headers={'X-CSRF-Token':other},**auth).status_code==404
    raw=json.dumps({'event':'payment.captured','payload':{'payment':{'entity':payment}}}).encode()
    assert c.post('/webhooks/razorpay',data=raw,content_type='application/json',base_url='https://localhost').status_code==403
    assert c.post(report+'/recover-payment',headers={'X-CSRF-Token':token},**auth).json=={'ok':True}
    assert b'Premium report unlocked' in c.get(report,**auth).data
    signature=hmac.new(b'webhook-test',raw,hashlib.sha256).hexdigest()
    assert c.post('/webhooks/razorpay',data=raw,content_type='application/json',headers={'X-Razorpay-Signature':signature},base_url='https://localhost').status_code==200
