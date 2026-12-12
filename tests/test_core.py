import hashlib,hmac,math
import pytest
from validators import validate_form, FEATURES
from model import CareerPredictor
from payments import Payments, PaymentError, AMOUNT

@pytest.fixture(scope='module')
def model(): return CareerPredictor()
@pytest.fixture
def form(): return dict.fromkeys(FEATURES,'5')
@pytest.mark.parametrize('value',['NaN','inf','-1','11','abc',''])
def test_bad_input(form,value):
    form['o_score']=value
    with pytest.raises(ValueError): validate_form(form)
@pytest.mark.parametrize('key,value',[('gpa','4.1'),('yoe','2.5'),('internships','-1'),('github_level','unknown'),('hackathons','51')])
def test_bad_profile(form,key,value):
    form[key]=value
    with pytest.raises(ValueError): validate_form(form)
def test_defaults(form):
    data=validate_form(form); assert data['features']==[5]*10 and data['yoe']==0
@pytest.mark.parametrize('score',[1,3,5,7,10])
def test_prediction(model,score):
    r=model.predict_career([score]*10); p=r['career_probabilities']; assert 1<=len(p)<=5 and all(0<x<=1 for x in p) and sum(p)<=1.000001 and p==sorted(p,reverse=True); assert 0<=r['viability_assessment']['score']<=1

def test_payment(tmp_path,monkeypatch):
    service=Payments(str(tmp_path/'payments.db'),'rzp_test_demo','secret'); rid=service.save('owner',{'premium':'secret'}); oid='order_1'; pid='pay_1'
    def api(method,path,**kw):
        if method=='POST': return dict(id=oid,amount=AMOUNT,currency='INR')
        return dict(id=pid,order_id=oid,amount=AMOUNT,currency='INR',status='captured')
    monkeypatch.setattr(service,'api',api)
    with pytest.raises(PaymentError): service.get(rid,'other')
    assert service.order(rid,'owner')==service.order(rid,'owner')==oid
    sig=hmac.new(b'secret',f'{oid}|{pid}'.encode(),hashlib.sha256).hexdigest()
    with pytest.raises(PaymentError): service.verify(rid,'owner',oid,pid,'bad')
    with pytest.raises(PaymentError): service.verify(rid,'owner',oid,pid,'非')
    with pytest.raises(PaymentError): service.verify(rid,'owner','order_2',pid,sig)
    assert not service.get(rid,'owner')['payment_id']
    service.verify(rid,'owner',oid,pid,sig); service.verify(rid,'owner',oid,pid,sig)
    assert service.get(rid,'owner')['payment_id']==pid
@pytest.mark.parametrize('change',[{'status':'authorized'},{'amount':1},{'currency':'USD'},{'order_id':'order_other'}])
def test_uncaptured_or_mismatched(tmp_path,monkeypatch,change):
    s=Payments(str(tmp_path/'p.db'),'rzp_test_demo','secret'); rid=s.save('owner',{}); oid='order_1'; pid='pay_1'
    def api(method,path,**kw):
        if method=='POST': return dict(id=oid,amount=AMOUNT,currency='INR')
        return dict(id=pid,order_id=oid,amount=AMOUNT,currency='INR',status='captured') | change
    monkeypatch.setattr(s,'api',api); s.order(rid,'owner'); sig=hmac.new(b'secret',f'{oid}|{pid}'.encode(),hashlib.sha256).hexdigest()
    with pytest.raises(PaymentError): s.verify(rid,'owner',oid,pid,sig)
    assert not s.get(rid,'owner')['payment_id']
def test_live_key_rejected(tmp_path):
    with pytest.raises(ValueError): Payments(str(tmp_path/'p.db'),'rzp_live_demo','secret')


def test_prune_preserves_outstanding_and_paid(tmp_path):
    import time
    from payments import TTL
    service = Payments(str(tmp_path/'prune.db'))
    expired, pending, paid = [service.save('owner', {}) for _ in range(3)]
    with service.db() as db:
        db.execute('UPDATE reports SET created=?', (int(time.time())-TTL-60,))
        db.execute('UPDATE reports SET order_id=? WHERE id=?', ('order_pending',pending))
        db.execute('UPDATE reports SET order_id=?,payment_id=? WHERE id=?', ('order_paid','pay_paid',paid))
    service.prune_expired()
    with service.db() as db:
        ids = {row['id'] for row in db.execute('SELECT id FROM reports')}
    assert ids == {pending,paid}
    with pytest.raises(PaymentError): service.get(expired,'owner')
