import gzip, json, sys, numpy as np, os
root = sys.argv[1]; out = sys.argv[2]
man = json.load(open(os.path.join(root, 'manifest.json')))
for idx in (0, 20):
    sh = man['shards'][idx]
    dst = os.path.join(out, 'shard.npz')
    with open(dst, 'wb') as o:
        for p in sh['parts']:
            pass
        import io
        data = b''.join(open(os.path.join(root, p['name']), 'rb').read() for p in sh['parts'])
        o.write(gzip.decompress(data))
    with np.load(dst, allow_pickle=False) as d:
        keys = list(d.keys())
        x, y, obs, hid = d['x'], d['y'], d['observed'], d['hidden']
        print(sh['name'], keys, x.shape, x.dtype)
        notobs = ~obs
        xm = np.moveaxis(x, 2, -1)  # N,12,H,W,10
        print(' x nonzero at unobserved:', int(np.count_nonzero(xm[notobs])), ' x nonzero at hidden:', int(np.count_nonzero(xm[hid])))
        print(' hidden frac', float(hid.mean()), 'observed frac', float(obs.mean()))
        # whole-date hidden? per sample, per date fraction hidden
        hd = hid.reshape(hid.shape[0], hid.shape[1], -1).any(-1)
        print(' dates with any hidden per sample:', hd.sum(1)[:10])
        od = obs.reshape(obs.shape[0], obs.shape[1], -1)
        print(' on hidden dates, observed any?', bool((od.any(-1) & hd).any()))
        print(' y==x at observed:', bool(np.allclose(np.moveaxis(y,2,-1)[obs], xm[obs])))
        print(' other keys shapes', {k: d[k].shape for k in keys if k not in ('x','y')})
    os.remove(dst)
