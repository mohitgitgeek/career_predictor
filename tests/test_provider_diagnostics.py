"""Provider failures are diagnosable without leaking provider error bodies."""
import json
import logging
import pytest
import requests
from payments import Payments, PaymentError

@pytest.mark.parametrize('status,description,category', [
    (400,'IP address is not whitelisted','ip_access_restriction'),
    (400,'Authentication failed','authentication_or_access'),
    (401,'Unauthorized','authentication_or_access'),
    (403,'Forbidden','authentication_or_access'),
    (429,'Too many requests','rate_limit'),
    (503,'Service unavailable','provider_server_error'),
    (400,'Invalid receipt','provider_rejection'),
])
def test_safe_provider_http_diagnostics(tmp_path,monkeypatch,caplog,status,description,category):
    key='rzp_test_synthetic_key'
    secret='synthetic_sensitive_secret'
    p=Payments(str(tmp_path/'db.sqlite'),key,secret)
    response=requests.Response()
    response.status_code=status
    response._content=json.dumps({'error':{'description':description+' '+secret,'metadata':{'key':key}}}).encode()
    monkeypatch.setattr(requests,'request',lambda *args,**kwargs:response)
    with caplog.at_level(logging.WARNING), pytest.raises(PaymentError,match='Payment provider unavailable'):
        p.api('POST','orders')
    assert f'operation=create_order status={status} category={category}' in caplog.text
    assert key not in caplog.text and secret not in caplog.text and description not in caplog.text

def test_non_json_provider_rejection(tmp_path,monkeypatch,caplog):
    p=Payments(str(tmp_path/'db.sqlite'),'rzp_test_demo','secret')
    response=requests.Response()
    response.status_code=502
    response._content=b'<html>private provider body</html>'
    monkeypatch.setattr(requests,'request',lambda *args,**kwargs:response)
    with pytest.raises(PaymentError,match='Payment provider unavailable'):
        p.api('POST','orders')
    assert 'status=502 category=provider_server_error' in caplog.text
    assert 'private provider body' not in caplog.text

@pytest.mark.parametrize('exception,category',[
    (requests.Timeout('private timeout details'),'timeout'),
    (requests.ConnectionError('private connection details'),'transport_or_invalid_response'),
    (ValueError('private response details'),'transport_or_invalid_response'),
])
def test_safe_provider_transport_diagnostics(tmp_path,monkeypatch,caplog,exception,category):
    p=Payments(str(tmp_path/'db.sqlite'),'rzp_test_demo','secret')
    def fail(*args,**kwargs):
        raise exception
    monkeypatch.setattr(requests,'request',fail)
    with pytest.raises(PaymentError,match='Payment provider unavailable'):
        p.api('GET','payments/pay_privateidentifier')
    assert f'operation=lookup_payment category={category}' in caplog.text
    assert 'private' not in caplog.text
