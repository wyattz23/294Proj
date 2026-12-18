import json,glob,os,sys
d=sys.argv[1] if len(sys.argv)>1 else 'out/s2v2'
rows=[]
for f in sorted(glob.glob(f'/scratch/users/xiangz/294Proj/{d}/*_result.json')):
    n=os.path.basename(f).replace('_result.json','')
    try: r=json.load(open(f))['result']
    except Exception: continue
    rows.append(dict(name=n,lik=r['config']['likelihood'],det=r['config']['detection'],
        lat=r['config']['latent'],lam=r['config'].get('lam_det'),beta=r['config'].get('beta'),
        mcar_r=r.get('mcar_pearson'),mcar_rmse=r.get('mcar_rmse'),mcar_pp=r.get('mcar_per_protein_r_median'),
        mnar_r=r.get('mnar_pearson'),mnar_rmse=r.get('mnar_rmse'),mnar_bias=r.get('mnar_bias'),
        mcar_ll=r.get('mcar_loglik'),mnar_ll=r.get('mnar_loglik'),auc=r.get('detection_auc'),
        mins=r.get('minutes')))
h=f"{'name':<15}{'lik':<9}{'det':<9}{'lat':>4}{'mcarR':>7}{'mcarRMSE':>9}{'ppR':>6}{'mnarR':>7}{'mnarRMSE':>9}{'mnarBIAS':>9}{'mcarLL':>8}{'mnarLL':>8}{'detAUC':>7}"
print(h); print('-'*len(h))
def f(v,d=3): return ('%.*f'%(d,v)) if isinstance(v,(int,float)) else '-'
for r in rows:
    print(f"{r['name']:<15}{r['lik']:<9}{r['det']:<9}{r['lat']:>4}{f(r['mcar_r']):>7}{f(r['mcar_rmse']):>9}{f(r['mcar_pp']):>6}{f(r['mnar_r']):>7}{f(r['mnar_rmse']):>9}{f(r['mnar_bias']):>9}{f(r['mcar_ll']):>8}{f(r['mnar_ll']):>8}{f(r['auc']):>7}")
