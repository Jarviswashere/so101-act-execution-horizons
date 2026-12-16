"""Recalculate the article's descriptive statistics with Python 3.9+.
No hardware, network access, model loading or third-party packages.
"""
import csv, json, math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
from math import dist, ceil, isclose

def read(name):
    with Path(__file__).with_name(name + '.csv').open(encoding='utf-8') as stream:
        return list(csv.DictReader(stream))

def replay():
    scores = defaultdict(dict)
    mae = defaultdict(list)
    for r in read('replay'):
        step = int(r['step'])
        key = int(r['episode']), int(r['frame'])
        assert key not in scores[step]
        ok = False
        event = None
        if r['error_s']:
            dt = float(r['error_s'])
            event = int(r['reference_frame']) - key[1] + round(24 * dt)
            assert isclose(24 * dt, round(24 * dt), abs_tol=1e-7)
            assert event == int(r['close_index']) and 1 <= event <= 97
            ok = abs(dt) <= 0.75 and float(r['error_mm']) <= 20
        assert ok == bool(int(r['passed']))
        scores[step][key] = (ok, event, int(r['cell']))
        mae[step].append(float(r['action_mae']))
    assert len(scores) == 5
    for k, rows in sorted(scores.items()):
        assert len(rows) == 240 and rows.keys() == scores[64000].keys()
        assert len({ep for ep, frame in rows}) == 176
        assert Counter(v[2] for v in rows.values()) == {c:20 for c in range(1,13)}
        print(k, 'replay passes', sum(v[0] for v in rows.values()),
              'mean action MAE', round(mean(mae[k]),3))
    passed = [idx for yes,idx,cell in scores[64000].values() if yes]
    assert len(passed) == 185
    # Zero-based start index. Detector requires samples i, i+1, i+2.
    for h in (80,92,100):
        print(h,'full events inside initial prefix',sum(i+2 < h for i in passed),
              'start inside prefix',sum(i < h for i in passed))
    print('Example 197/237', scores[64000][197,237])

def position(r, chain):
    # Apply fixed joint transforms and local Z rotations from tip to base.
    point = [0, 0, 0, 1]
    for link in reversed(chain):
        if link['ticks']:
            angle = float(r['observed_'+link['joint']]) * link['ticks'] * math.pi / (100*4095)
            c, s = math.cos(angle), math.sin(angle)
            x, y = point[:2]
            point[:2] = [c*x-s*y,s*x+c*y]
        point = [sum(x*y for x,y in zip(row, point)) for row in link['origin']]
    return [1000*x for x in point[:3]]

def height(r, chain):
    return position(r,chain)[2]

def reach():
    chain=json.loads(Path(__file__).with_name('geometry.json').read_text())
    groups=defaultdict(dict)
    for r in read('reach-check'):
        groups[int(r['trial'])][int(r['action_number'])]=r
    assert set(groups)==set(range(1,21))
    first,second=set(),set()
    for trial, rows in groups.items():
        assert set(rows)=={1,101,121,201,221}
        origin=position(rows[1], chain)
        d={j:dist(position(r,chain),origin) for j,r in rows.items()}
        assert all(isclose(float(rows[j]['distance_from_start_mm']),v,abs_tol=1e-7) for j,v in d.items())
        if d[121]<d[101]:first.add(trial)
        if d[221]<d[201]:second.add(trial)
    print('Closer to start, first window:',sorted(first),'second:',sorted(second),'both:',sorted(first&second))
    assert first=={4,18,19} and second=={6,9,10,12,17}

def pilots():
    chain=json.loads(Path(__file__).with_name('geometry.json').read_text())

    for name in ('70k','75k'):
        rows = [r for r in read('pilot-traces') if r['checkpoint']==name]
        assert [int(r['action_number']) for r in rows] == list(range(1,401))
        z=[height(r,chain) for r in rows]
        assert all(isclose(a,float(r['model_z_mm']),abs_tol=1e-7) for a,r in zip(z,rows))
        print(name,'height relative to start, mm (1, 101, 121)', [round(z[j]-z[0],1) for j in (0,100,120)],
              'drop from 101 to 121',round(z[100]-z[120],1),
              'limited target at 101', round(float(rows[100]['limit_target_at_101']),1))
        print(name, 'requested shoulder lift at 100 and 101',
              [round(float(rows[i]['requested_shoulder_lift']),1) for i in (99,100)],
              'measured at 121',round(float(rows[120]['observed_shoulder_lift']),1))

def physical():
    trials = read('physical')
    assert len(trials) == 60 and all(r['runner']=='unscored' for r in trials)
    times = defaultdict(list)
    for r in read('send-times'):
        t = times[int(r['execute']),int(r['trial'])]
        assert int(r['action_index']) == len(t)
        t.append(float(r['t_s']))
    pairs = defaultdict(dict)
    edge, interior = [], []
    for h in (80,92,100):
        group = [r for r in trials if int(r['execute'])==h]
        assert [int(r['trial']) for r in group]==list(range(1,21))
        periods = []
        for r in group:
            j = int(r['trial'])
            pairs[h][j] = r
            t = times[h,j]
            assert int(r['policy_calls']) == len(t)
            assert len(t) + int(r['setup_rows']) + int(r['return_rows']) == int(r['send_rows'])
            assert ceil(len(t)/h) == int(r['network_calls'])
            assert int(r['slow_warnings']) > 0
            assert r['outcome'] in ('Placed','Miss')
            for i in range(1,len(t)):
                assert t[i] > t[i-1]
                if i%h==0:
                    periods.append(t[i]-t[i-h])
                    edge.append(t[i]-t[i-1])
                else:
                    interior.append(t[i]-t[i-1])
        print(h, Counter(r['outcome'] for r in group),
              'miss IDs',[int(r['trial']) for r in group if r['outcome']=='Miss'],
              'intervals',len(periods),'median s',round(median(periods),3),
              'runs with clamp warnings',sum(int(r['clamp_warnings'])>0 for r in group))
    print('Gaps in ms (count, min, median, max)')
    for name,values in [('inside',interior),('boundary',edge)]:
        print(name,len(values),*(round(f(values)*1000,2) for f in (min,median,max)))
    offsets = []
    joint = Counter()
    for i in range(1,21):
        a,b = pairs[80][i],pairs[100][i]
        def xy(r):
            return float(r['x_px']),float(r['y_px'])
        gap = round(dist(xy(a),xy(b)),2)
        assert gap == float(b['offset_from_80_px'])
        offsets.append(gap)
        assert any(float(a[k])!=float(b[k]) for k in a if k.startswith('start_'))
        joint[a['outcome'],b['outcome']] += 1
    print('Image offsets median and max (px)',median(offsets),max(offsets))
    print('Paired labels 80,100',joint)

if __name__=='__main__':
    pilots()
    reach()
    replay()
    physical()
