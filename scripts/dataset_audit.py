"""Read-only dataset quality audit; never fabricate observations or accuracy."""
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

def audit(path):
    with open(path,encoding='utf-8-sig',newline='') as stream:
        rows=list(csv.DictReader(stream))
    counts=Counter(row['Career'].strip() for row in rows)
    columns=[key for key in rows[0] if key!='Career'] if rows else []
    invalid=0
    for row in rows:
        try:
            if not row['Career'].strip() or not all(math.isfinite(float(row[k])) and 1<=float(row[k])<=10 for k in columns): invalid+=1
        except (ValueError,TypeError): invalid+=1
    return {'records':len(rows),'career_labels':len(counts),'singleton_labels':sum(n==1 for n in counts.values()),'minimum_records_per_label':min(counts.values(),default=0),'invalid_rows':invalid,'duplicate_rows':len(rows)-len({tuple(row.items()) for row in rows}),'stratified_holdout_possible':bool(counts) and min(counts.values())>=2,'independent_validation':'not established'}

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('path',nargs='?',default=str(Path(__file__).resolve().parents[1]/'Data_final.csv'))
    args=parser.parse_args()
    print(json.dumps(audit(args.path),indent=2))
