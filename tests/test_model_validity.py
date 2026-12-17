import pytest
from model import CareerPredictor

def test_profile_index_excludes_unvalidated_confidence_and_missing_preferences():
    m=CareerPredictor()
    r=m.predict_career([5]*10)
    assert set(r['excluded_factors'])=={'model_confidence','domain_match','company_match'}
    assert r['profile_index_version']==2
    weights=m.domain_weights.get(r['effective_domain'],m.domain_weights['default'])
    active={k:weights.get(k,0) for k in r['readiness_factors'] if k not in r['excluded_factors']}
    expected=sum(r['readiness_factors'][k]*w for k,w in active.items())/sum(active.values())
    assert r['viability_assessment']['score']==pytest.approx(expected)
    assert 0<=expected<=1

def test_unknown_company_not_penalised_as_mismatch():
    m=CareerPredictor()
    r=m.predict_career([5]*10,target_company='unmapped employer')
    assert 'company_match' in r['excluded_factors']
