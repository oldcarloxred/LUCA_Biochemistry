import json, os
p = '../analysis_outputs/permanova_by_domain_results.json'
if not os.path.exists(p):
    raise SystemExit('No se encontró permanova_by_domain_results.json')
r = json.load(open(p))
ssb = r.get('ss_between', None)
ssw = r.get('ss_within', None)
if ssb is None or ssw is None:
    print('No hay ss_between/ss_within en el JSON; imprime el archivo para revisarlo.')
else:
    pseudo_r2 = ssb / (ssb + ssw) if (ssb+ssw)>0 else 0.0
    out = {'ss_between': ssb, 'ss_within': ssw, 'pseudo_R2': pseudo_r2}
    print(json.dumps(out, indent=2))
