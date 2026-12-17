import os,secrets,hashlib,hmac,json
import pytest
from payments import Payments,PaymentError,AMOUNT
from accounts import Accounts,AccountError

@pytest.mark.parametrize('backend',['sqlite','postgres'])
def test_recovery_and_privacy(tmp_path,backend):
    url=os.environ.get('TEST_DATABASE_URL') if backend=='postgres' else None
    if backend=='postgres' and not url: pytest.skip('Disposable PostgreSQL required')
    p=Payments(str(tmp_path/'recovery.db'),database_url=url)
    a=Accounts(p.store)
    username='recover_'+secrets.token_hex(5)
    password='original strong password'
    uid=a.register(username,password)
    rid=p.save(uid,{'private':'assessment'})
    token=a.start_session(uid)
    code=a.issue_recovery(uid,password)
    with pytest.raises(AccountError): a.reset_password(username,'wrong','replacement password')
    a.reset_password(username,code,'replacement password')
    assert not a.session_valid(token,uid)
    with pytest.raises(AccountError): a.reset_password(username,code,'another password')
    with pytest.raises(AccountError): a.authenticate(username,password)
    assert a.authenticate(username,'replacement password')==uid
    assert p.get(rid,uid)
    a.delete_account(uid,'replacement password')
    with pytest.raises(PaymentError): p.get(rid,uid)
    with pytest.raises(AccountError): a.authenticate(username,'replacement password')

def test_reconcile(tmp_path,monkeypatch):
    p=Payments(str(tmp_path/'webhook.db'),'rzp_test_demo','fake')
    rid=p.save('owner',{})
    def api(method,path,**kwargs):
        if method=='POST': return dict(id='order_demo',amount=AMOUNT,currency='INR')
        return dict(id='pay_demo',order_id='order_demo',amount=AMOUNT,currency='INR',status='captured')
    monkeypatch.setattr(p,'api',api)
    assert not p.reconcile('order_unknown','pay_demo')
    assert p.order(rid,'owner')=='order_demo'
    assert p.reconcile('order_demo','pay_demo')
    assert p.reconcile('order_demo','pay_demo')
    assert p.get(rid,'owner')['payment_id']=='pay_demo'
    with pytest.raises(PaymentError): p.reconcile('order_demo','pay_other')
    with pytest.raises(PaymentError): p.reconcile(None,'bad')
