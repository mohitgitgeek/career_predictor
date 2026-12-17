"""Validate untrusted assessment submissions against the HTML form contract."""
import math

FEATURES = ('o_score','c_score','e_score','a_score','n_score','numerical','spatial','perceptual','abstract','verbal')
CHOICES = {'education_level': ('high_school','associate','bachelor','master','phd'), 'degree_field': ('stem','business','arts','medicine','law','other'), 'github_level': ('none','low','medium','high'), 'leadership_level': ('none','some','extensive'), 'favorite_domain': ('','technology','healthcare','finance','creative','engineering')}
RANGES = {'gpa': (0,4,3.0), 'yoe': (0,40,0), 'internships': (0,10,0), 'hackathons': (0,50,0), 'communication_score': (1,10,5.0), 'dsa_score': (1,10,5.0), 'system_design_score': (1,10,5.0)}

def validate_form(form):
    def number(key, lo, hi, default=None, integer=False):
        try:
            raw = form.get(key, default)
            value = float(raw if raw != '' else default)
            if not math.isfinite(value) or not lo <= value <= hi or (integer and not value.is_integer()):
                raise ValueError
            return int(value) if integer else value
        except (TypeError, ValueError, OverflowError):
            raise ValueError(f'{key} must be a number between {lo} and {hi}.') from None
    def string(key):
        value = form.get(key, '').strip()
        if len(value) > 500:
            raise ValueError(f'{key} is too long.')
        return value
    out = {'features': [number(k,1,10) for k in FEATURES]}
    for key,(lo,hi,default) in RANGES.items():
        out[key] = number(key,lo,hi,default,isinstance(default,int))
    defaults = {'education_level':'bachelor','degree_field':'stem','github_level':'low','leadership_level':'none','favorite_domain':''}
    for key, allowed in CHOICES.items():
        value = form.get(key, defaults[key])
        if value not in allowed: raise ValueError(f'Invalid {key}.')
        out[key] = value or None
    for key, target in [('coding_rank','competitive_coding_rank'),('target_company','target_company')]:
        out[target] = string(key) or None
    for key,target in [('disciplines','familiar_disciplines'),('certifications','certifications')]:
        out[target] = [s.strip() for s in string(key).split(',') if s.strip()]
    out['open_source'] = 'open_source' in form
    return out
