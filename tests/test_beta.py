import os
import pytest
from app import create_app

def test_cloud_fails_closed(tmp_path):
    with pytest.raises(ValueError,match='private access token'):
        create_app({'CLOUD_MODE':True,'BETA_ACCESS_TOKEN':'','PAYMENT_DB':str(tmp_path/'b.db')})

def test_private_beta_gate(tmp_path):
    url=os.environ.get('TEST_DATABASE_URL')
    if not url: pytest.skip('Disposable PostgreSQL required')
    app=create_app({'TESTING':True,'CLOUD_MODE':True,'BETA_ACCESS_TOKEN':'b'*48,
                    'SECRET_KEY':'s'*48,'DATABASE_URL':url,'SESSION_COOKIE_SECURE':True,
                    'PAYMENT_DB':str(tmp_path/'b.db'),'RAZORPAY_KEY_ID':'','RAZORPAY_KEY_SECRET':''})
    c=app.test_client()
    assert c.get('/healthz').status_code==200
    assert c.get('/').status_code==401
    assert c.get('/',auth=('beta','wrong')).status_code==401
    assert c.get('/',auth=('beta','b'*48),base_url='https://localhost').status_code==200
    assert c.get('/dashboard').status_code==401
