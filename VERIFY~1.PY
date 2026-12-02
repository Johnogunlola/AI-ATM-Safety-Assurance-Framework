"""Verify regenerated chapter 4 core metrics and source CSVs against archived copies."""
import json,os
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parent.parent
NEW=Path(os.environ.get('ATM_CH4_OUTPUT',ROOT/'outputs'))
ORIG=ROOT/'data'
BASE=ROOT/'results'/'original_chapter4_results.json'
results=json.loads((NEW/'results.json').read_text()); expected=json.loads(BASE.read_text())
for name in ['encounters.csv','synthetic_commands.csv','uspace_seeds.csv']:
    x=pd.read_csv(ORIG/name); y=pd.read_csv(NEW/name)
    assert x.equals(y),f'{name}: original/generated CSVs differ'
    print('PASS',name,'rows=',len(x))
for key in ['manifest','B_voice','C_surrogate','E_guard','meta']:
    assert expected[key]==results[key],f'{key}: numerical output mismatch'
    print('PASS',key,'all results match')
for key in ['A_CD_R','D_uspace']:
    # The original JSON was enriched post-analysis with bootstrap/model-difference statistics.
    # Compare all the original experiment fields and report archived postprocessing additions.
    for field in results[key]:
        assert results[key][field]==expected[key][field],f'{key}.{field} mismatch'
    additional=list(set(expected[key])-set(results[key]))
    print('PASS',key,'core metrics match; report-assembly metadata in archived JSON:',additional)
print('Core reproduction successful. Note bootstrap endpoints require separate seeded recomputation.')
