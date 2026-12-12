"""Explicit opt-in smoke test for an operator-owned staging deployment.
Creates one disposable guest report. Does not call checkout.
"""
import os
from urllib.parse import urlsplit,urljoin
from html.parser import HTMLParser
import requests

class CSRF(HTMLParser):
    token=None
    def handle_starttag(self, tag, attrs):
        attrs=dict(attrs)
        if tag=='input' and attrs.get('name')=='csrf':
            self.token=attrs.get('value')

def main():
    base=os.environ['BETA_URL'].rstrip('/')+'/'
    parsed=urlsplit(base)
    if parsed.scheme!='https' or not parsed.hostname or parsed.username or parsed.password:
        raise SystemExit('Use the operator-owned HTTPS beta URL.')
    with requests.Session() as client:
        def get(path,**kwargs):
            return client.get(urljoin(base,path),timeout=15,allow_redirects=False,**kwargs)
        assert get('healthz').status_code==200
        assert get('').status_code==401
        client.auth=('beta',os.environ['BETA_ACCESS_TOKEN'])
        response=get('')
        assert response.status_code==200
        assert all(label in response.text for label in ('Sign In','Create Account','Use as Guest'))
        response=get('assessment')
        assert response.status_code==200
        parser=CSRF()
        parser.feed(response.text)
        assert parser.token
        from validators import FEATURES
        result=client.post(urljoin(base,'predict'),data=dict.fromkeys(FEATURES,'5') | {'csrf':parser.token},timeout=15,allow_redirects=False)
        assert result.status_code==303
        location=urljoin(base,result.headers['Location'])
        assert urlsplit(location).netloc==parsed.netloc and urlsplit(location).scheme=='https'
        report=client.get(location,timeout=15,allow_redirects=False)
        assert report.status_code==200 and 'What to do next' in report.text
        assert 'Your Action Plan' not in report.text
        with requests.Session() as stranger:
            stranger.auth=client.auth
            assert stranger.get(location,timeout=15,allow_redirects=False).status_code==404
        print('PASS: HTTPS beta gate, health, assessment, report isolation, free report')
if __name__=='__main__': main()
