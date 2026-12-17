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


@pytest.mark.parametrize('backend',['sqlite','postgres'])
def test_revoked_session_replay_and_rate_limit(tmp_path,backend):
    import secrets
    url=os.environ.get('TEST_DATABASE_URL') if backend=='postgres' else None
    if backend=='postgres' and not url:
        pytest.skip('Set TEST_DATABASE_URL to a disposable PostgreSQL database')
    config={'TESTING':True,'SECRET_KEY':'test','PAYMENT_DB':str(tmp_path/'security.db'),'DATABASE_URL':url,'RAZORPAY_KEY_ID':'','RAZORPAY_KEY_SECRET':''}
    app=create_app(config)
    client=app.test_client()
    address='10.'+'.'.join(str(b) for b in secrets.token_bytes(3))
    def csrf(c):
        with c.session_transaction() as s: return s['csrf']
    username='security_'+secrets.token_hex(5)
    client.get('/account/register')
    assert client.post('/account/register',data={'csrf':csrf(client),'username':username,'password':'a sufficiently long password'},environ_overrides={'REMOTE_ADDR':address}).status_code==303
    saved_cookie=client.get_cookie('session').value
    assert client.get('/dashboard').status_code==200
    assert client.post('/logout',data={'csrf':csrf(client)}).status_code==303
    attacker=app.test_client()
    attacker.set_cookie('session',saved_cookie)
    assert attacker.get('/dashboard').status_code==302
    attacker.get('/account/login')
    unknown='unknown_'+secrets.token_hex(5)
    for _ in range(10):
        assert attacker.post('/account/login',data={'csrf':csrf(attacker),'username':unknown,'password':'wrong'},environ_overrides={'REMOTE_ADDR':address}).status_code==400
    response=attacker.post('/account/login',data={'csrf':csrf(attacker),'username':unknown,'password':'wrong'},environ_overrides={'REMOTE_ADDR':address})
    assert response.status_code==429
    assert response.headers['Retry-After']=='900'
