"""Real Chromium smoke test; run separately from latency benchmarks."""
import tempfile
import threading
from pathlib import Path
from werkzeug.serving import make_server
from playwright.sync_api import sync_playwright
from app import create_app

def main():
    with tempfile.TemporaryDirectory() as directory:
        app=create_app({'TESTING':True,'SECRET_KEY':'browser-test','PAYMENT_DB':str(Path(directory)/'browser.db'),'RAZORPAY_KEY_ID':'','RAZORPAY_KEY_SECRET':''})
        server=make_server('127.0.0.1',0,app,threaded=True)
        thread=threading.Thread(target=server.serve_forever,daemon=True)
        thread.start()
        try:
            with sync_playwright() as p:
                browser=p.chromium.launch()
                for width in (360,1280):
                    page=browser.new_page(viewport={'width':width,'height':900})
                    errors=[]
                    page.on('pageerror',lambda error: errors.append(str(error)))
                    page.goto(f'http://127.0.0.1:{server.server_port}/')
                    def fit():
                        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth'), f'Overflow at {width}px'
                    fit()
                    assert page.get_by_role('heading',name='Career Predictor',exact=True).is_visible()
                    page.get_by_role('link',name='Sign In',exact=True).click()
                    assert page.get_by_role('heading',name='Sign in',exact=True).is_visible()
                    page.go_back()
                    page.get_by_role('link',name='Create Account',exact=True).click()
                    assert page.get_by_role('heading',name='Create your account',exact=True).is_visible()
                    page.go_back()
                    page.get_by_role('link',name='Use as Guest',exact=True).click()
                    page.wait_for_url('**/assessment')
                    fit()
                    for step in range(4):
                        page.locator('#nextBtn').click()
                        fit()
                    page.locator('#prevBtn').click()
                    page.locator('#nextBtn').click()
                    page.locator('#submitBtn').click()
                    page.wait_for_url('**/report/**')
                    assert page.get_by_text('What to do next',exact=True).is_visible()
                    assert page.get_by_text('Unlock detailed career report',exact=True).is_visible()
                    assert not page.get_by_text('Your Action Plan',exact=True).count()
                    fit()
                    assert not errors,errors
                    page.close()
                browser.close()
        finally:
            server.shutdown()
            thread.join(timeout=5)

if __name__=='__main__': main()
