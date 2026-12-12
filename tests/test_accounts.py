import os
import pytest
from app import create_app
from validators import FEATURES

@pytest.mark.parametrize('backend',['sqlite','postgres'])
def test_account_report_recovery(tmp_path,backend):
    url=os.environ.get('TEST_DATABASE_URL') if backend=='postgres' else None
    if backend=='postgres' and not url:
        pytest.skip('Set TEST_DATABASE_URL to a disposable PostgreSQL database')
    config={'TESTING':True,'SECRET_KEY':'test','PAYMENT_DB':str(tmp_path/'account.db'),'DATABASE_URL':url,'RAZORPAY_KEY_ID':'','RAZORPAY_KEY_SECRET':''}
    app=create_app(config)
    c=app.test_client(); c.get('/')
    def token(client):
        with client.session_transaction() as s: return s['csrf']
    r=c.post('/predict',data=dict.fromkeys(FEATURES,'5') | {'csrf':token(c)})
    assert r.status_code==303
    import secrets
    username='student_'+secrets.token_hex(6)
    password='correct horse battery'
    assert c.post('/account/register',data={'csrf':token(c),'username':username,'password':password}).status_code==303
    assert c.get(r.location).status_code==200
    assert c.post('/logout',data={'csrf':token(c)}).status_code==303
    fresh=create_app(config).test_client()
    assert fresh.get(r.location).status_code==404
    fresh.get('/account/login')
    assert fresh.post('/account/login',data={'csrf':token(fresh),'username':username,'password':'wrong'}).status_code==400
    assert fresh.post('/account/login',data={'csrf':token(fresh),'username':username,'password':password}).status_code==303
    assert fresh.get(r.location).status_code==200
    assert r.location.encode() in fresh.get('/dashboard').data
