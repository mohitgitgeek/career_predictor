import os,secrets,threading
from concurrent.futures import ThreadPoolExecutor
import pytest
from payments import Payments,PaymentError,AMOUNT
from accounts import Accounts,AccountError
from app import create_app

@pytest.mark.parametrize('backend',['sqlite','postgres'])
def test_order_claim_across_instances(tmp_path,monkeypatch,backend):
    url=os.environ.get('TEST_DATABASE_URL') if backend=='postgres' else None
    if backend=='postgres' and not url: pytest.skip('Disposable PostgreSQL required')
    path=str(tmp_path/'order.db')
    a=Payments(path,'rzp_test_demo','fake',url)
    b=Payments(path,'rzp_test_demo','fake',url)
    rid=a.save('owner',{})
    entered=threading.Event()
    release=threading.Event()
    calls=[]
    oid='order_'+secrets.token_hex(8)
    def api(method,path,**kwargs):
        calls.append(path)
        entered.set()
        assert release.wait(10)
        return dict(id=oid,amount=AMOUNT,currency='INR')
    monkeypatch.setattr(a,'api',api)
    monkeypatch.setattr(b,'api',api)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first=pool.submit(a.order,rid,'owner')
        try:
            assert entered.wait(10)
            with pytest.raises(PaymentError,match='reconciliation'): b.order(rid,'owner')
        finally: release.set()
        assert first.result(timeout=10)==oid
    assert b.order(rid,'owner')==oid
    assert len(calls)==1

def test_ambiguous_order_failure_is_not_retried(tmp_path,monkeypatch):
    p=Payments(str(tmp_path/'unknown.db'),'rzp_test_demo','fake')
    a=Accounts(p.store)
    uid=a.register('student','a sufficiently long password')
    rid=p.save(uid,{})
    calls=[]
    def fail(*args,**kwargs):
        calls.append(1)
        raise PaymentError('Provider timeout')
    monkeypatch.setattr(p,'api',fail)
    with pytest.raises(PaymentError,match='timeout'): p.order(rid,uid)
    with pytest.raises(PaymentError,match='reconciliation'): p.order(rid,uid)
    assert len(calls)==1
    with pytest.raises(AccountError,match='outstanding'): a.delete_account(uid,'a sufficiently long password')

def test_proxy_is_opt_in(tmp_path):
    from flask import request
    config={'TESTING':True,'SECRET_KEY':'test','PAYMENT_DB':str(tmp_path/'proxy.db'),'RAZORPAY_KEY_ID':'','RAZORPAY_KEY_SECRET':''}
    for hops,expected in [(0,'127.0.0.1'),(1,'203.0.113.9')]:
        app=create_app(config | {'TRUSTED_PROXY_HOPS':hops})
        app.add_url_rule('/probe','probe',lambda:request.remote_addr)
        assert app.test_client().get('/probe',headers={'X-Forwarded-For':'198.51.100.1, 203.0.113.9'}).text==expected

def test_signed_webhook(tmp_path,monkeypatch):
    import hashlib,hmac,json
    app=create_app({'TESTING':True,'SECRET_KEY':'x'*64,'PAYMENT_DB':str(tmp_path/'webhook.db'),'RAZORPAY_KEY_ID':'rzp_test_demo','RAZORPAY_KEY_SECRET':'test-secret','RAZORPAY_WEBHOOK_SECRET':'webhook-test'})
    p=app.extensions['career_payments']
    rid=p.save('owner',{})
    def api(method,path,**kwargs):
        if method=='POST': return dict(id='order_demo',amount=AMOUNT,currency='INR')
        return dict(id='pay_demo',order_id='order_demo',amount=AMOUNT,currency='INR',status='captured')
    monkeypatch.setattr(p,'api',api)
    p.order(rid,'owner')
    raw=json.dumps({'event':'payment.captured','payload':{'payment':{'entity':{'id':'pay_demo','order_id':'order_demo'}}}}).encode()
    c=app.test_client()
    assert c.post('/webhooks/razorpay',data=raw,content_type='application/json').status_code==403
    signature=hmac.new(b'webhook-test',raw,hashlib.sha256).hexdigest()
    for _ in range(2):
        assert c.post('/webhooks/razorpay',data=raw,content_type='application/json',headers={'X-Razorpay-Signature':signature}).status_code==200
    assert p.get(rid,'owner')['payment_id']=='pay_demo'
