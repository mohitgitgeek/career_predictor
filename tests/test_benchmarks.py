"""Repeatable engineering targets; not a substitute for hosted load or user testing."""
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
import statistics
from model import CareerPredictor
from app import create_app
from validators import FEATURES

def p95(values):
    return statistics.quantiles(values,n=100,method='inclusive')[94]

def test_model_latency():
    model=CareerPredictor()
    model.predict_career([5]*10)
    timings=[]
    for i in range(500):
        t=perf_counter()
        model.predict_career([1+(i%10)]*10)
        timings.append((perf_counter()-t)*1000)
    print(f'model p95: {p95(timings):.3f} ms')
    assert p95(timings)<10

def test_50_concurrent_assessments(tmp_path):
    app=create_app({'TESTING':True,'SECRET_KEY':'test','PAYMENT_DB':str(tmp_path/'load.db'),'RAZORPAY_KEY_ID':'','RAZORPAY_KEY_SECRET':''})
    def run(i):
        with app.test_client() as c:
            c.get('/')
            with c.session_transaction() as session: token=session['csrf']
            start=perf_counter()
            response=c.post('/predict',data=dict.fromkeys(FEATURES,str(1+i%10)) | {'csrf':token})
            assert response.status_code==303
            assert c.get(response.location).status_code==200
            return (perf_counter()-start)*1000
    with ThreadPoolExecutor(max_workers=50) as pool: durations=list(pool.map(run,range(50)))
    print(f'50 concurrent local assessment flows: p50={statistics.median(durations):.3f} ms, p95={p95(durations):.3f} ms, max={max(durations):.3f} ms')
    assert p95(durations)<500

def test_persistence_and_health(tmp_path):
    config={'TESTING':True,'SECRET_KEY':'test','PAYMENT_DB':str(tmp_path/'restart.db'),'RAZORPAY_KEY_ID':'','RAZORPAY_KEY_SECRET':''}
    c=create_app(config).test_client()
    assert c.get('/healthz').json=={'status':'ok'}
    c.get('/')
    with c.session_transaction() as session: token=session['csrf']
    r=c.post('/predict',data=dict.fromkeys(FEATURES,'5') | {'csrf':token})
    assert r.status_code==303
    cookie=c.get_cookie('session')
    fresh=create_app(config).test_client()
    fresh.set_cookie('session',cookie.value)
    assert fresh.get(r.location).status_code==200
