import pytest
import flask
from app import create_app
from validators import FEATURES

def test_routes(tmp_path):
    app=create_app({'TESTING':True,'SECRET_KEY':'test','PAYMENT_DB':str(tmp_path/'p.db'),'RAZORPAY_KEY_ID':'','RAZORPAY_KEY_SECRET':''})
    client=app.test_client(); assert client.get('/').status_code==200
    assert client.post('/predict').status_code==403
    with client.session_transaction() as s: token=s['csrf']
    assert client.post('/predict',data={'csrf':token}).status_code==400
    response=client.post('/predict',data=dict.fromkeys(FEATURES,'5') | {'csrf':token})
    assert response.status_code==303
    page=client.get(response.location); assert page.status_code==200 and b'Unlock detailed career report' in page.data and b'Your Action Plan' not in page.data
    assert app.test_client().get(response.location).status_code==404
    assert client.get('/.env').status_code==404
    assert client.get('/static/.env').status_code==404

@pytest.mark.parametrize('config', [
    {'RAZORPAY_KEY_ID':'rzp_test_demo','RAZORPAY_KEY_SECRET':''},
    {'RAZORPAY_KEY_ID':'rzp_test_demo','RAZORPAY_KEY_SECRET':'fake','SECRET_KEY':'short'},
    {'RAZORPAY_KEY_ID':'','RAZORPAY_KEY_SECRET':'','SECRET_KEY':'short','SESSION_COOKIE_SECURE':True},
])
def test_invalid_secret_config(tmp_path,config):
    with pytest.raises(ValueError):
        create_app({'PAYMENT_DB':str(tmp_path/'p.db'), **config})

def test_form_preserves_values_and_frontend(tmp_path):
    app=create_app({'TESTING':True,'SECRET_KEY':'test','PAYMENT_DB':str(tmp_path/'ui.db'),'RAZORPAY_KEY_ID':'','RAZORPAY_KEY_SECRET':''})
    c=app.test_client()
    page=c.get('/assessment')
    assert b'step-progress' in page.data and b'assessment.js' in page.data
    with c.session_transaction() as session: token=session['csrf']
    form=dict.fromkeys(FEATURES,'5') | {'csrf':token,'gpa':'4.5','target_company':'Example & Co'}
    response=c.post('/predict',data=form)
    assert response.status_code==400
    assert b'Example &amp; Co' in response.data
    assert b'value="4.5"' in response.data
    for asset in ('assessment.js','checkout.js','report.js','styles.css'):
        assert c.get('/static/'+asset).status_code==200


def test_welcome_navigation(tmp_path):
    app=create_app({'TESTING':True,'SECRET_KEY':'test','PAYMENT_DB':str(tmp_path/'welcome.db'),'RAZORPAY_KEY_ID':'','RAZORPAY_KEY_SECRET':''})
    c=app.test_client()
    page=c.get('/')
    assert page.status_code==200
    for label,path in [('Sign In','/account/login'),('Create Account','/account/register'),('Use as Guest','/assessment')]:
        assert label.encode() in page.data and ('href="'+path+'"').encode() in page.data
        assert c.get(path).status_code==200
    assert b'mainForm' not in page.data
    assert b'mainForm' in c.get('/assessment').data
    assert c.get('/static/welcome.css').status_code==200
