"""Use all Inkscape groups in one pass, reserving a single translation group as queries."""
import subprocess,sys,json,csv,numpy as np
n=(len(np.load('projections.npz')['inkscape'])-1)*8
sec,rss,logits=json.loads(subprocess.check_output([sys.executable,'bench.py',str(n),'tiled']))
print(n,2*n+8,sec,rss)
with open('longest.csv','w') as f:
    w=csv.writer(f);w.writerow(['records','positions','method','seconds','peak_mib'])
    w.writerow([n,n*2+8,'tiled',sec,rss])
with open('longest_logits.json','w') as f:json.dump(logits,f)
