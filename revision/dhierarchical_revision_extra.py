# %% [markdown]
# # D-Hierarchical — extra checks (InSDN only)
#
# Two additions to the revision experiments; data loader, splits, models and training loop are unchanged.
#
# 1. **ResNorm split:** GCT baseline (V1), + residual connections only (V2r), + LayerNorm only (V2n), + both (V2);
#    IP+Proto+Port and IP keys, seeds 0–4 (40 runs).
# 2. **Trees with IP-key node features:** LightGBM and Random Forest on edge+node features, seeds 0–9 (20 runs).
#
# **Kaggle:** Accelerator = GPU T4, Internet = On, input = InSDN dataset only. Do not attach earlier results.
# Use *Save Version → Save & Run All (Commit)*. Output: `ek_deney_results.zip`.

# %%
import subprocess, sys, importlib
def _has(m):
    try:
        importlib.import_module(m); return True
    except Exception:
        return False
for _mod, _pkg in [('torch_geometric', 'torch_geometric'), ('lightgbm', 'lightgbm'), ('imblearn', 'imbalanced-learn')]:
    if not _has(_mod):
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', _pkg])
print('packages ready')

# %%
# ═══ SETUP ═══════════════════════════════════════════════════════
import os, gc, time, math, json, glob, zipfile, platform, ipaddress, traceback, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import scipy
import sklearn
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Linear, LSTM
import torch_geometric
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import softmax as pyg_softmax
from sklearn.model_selection import train_test_split, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from scipy import stats as st

QUICK = os.environ.get('REV_QUICK') == '1'          # tiny smoke test only
SEEDS = [0, 1, 2, 3, 4]                              # = the five InSDN splits behind Table 4
RUN = dict(S1=False, S2=False, S3=False, S4=False, S5=False, S6=False, S7=False, S9=False, S10=False)   # only the two extra checks below
SEEDS_EXTRA = [5, 6, 7, 8, 9]                        # extra splits for the headline comparisons (S10)
RARE_MAX = 200                                       # classes with < 200 flows in total count as rare
if os.environ.get('REV_SECTIONS') is not None:            # e.g. REV_SECTIONS=S2,S3
    RUN = {k: k in os.environ['REV_SECTIONS'].split(',') for k in RUN}

# Settings copied unchanged from dhierarchical_evaluation_1.py
HIDDEN, EPOCHS, PATIENCE, LR, BATCH = 128, 30, 8, 1e-3, 512
RF_TREES, LGB_TREES = 200, 600
MIN_SUPPORT, CAL_GRID, CAL_ROUNDS = 10, np.arange(-4.0, 4.0001, 0.25), 3
# Settings of the new experiments
GROUP_FOLDS = 5          # host-disjoint folds
NN_BATCH = 1024          # MLP / 1D-CNN / LSTM baselines (not graph models)
TIME_BUDGET_H = 11.3     # stop starting new runs after this (Kaggle limit is 12 h)
if QUICK:
    SEEDS, HIDDEN, EPOCHS, PATIENCE, RF_TREES, LGB_TREES = [0, 1], 16, 2, 1, 20, 30
    SEEDS_EXTRA = [5]

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
OUT_DIR = os.environ.get('REV_OUT') or ('/kaggle/working' if os.path.isdir('/kaggle/working') else '.')
CKPT_DIR = os.path.join(OUT_DIR, 'rev2_checkpoints')
os.makedirs(CKPT_DIR, exist_ok=True)
T_START = time.time()
GPU_NAME = torch.cuda.get_device_name(0) if device.type == 'cuda' else 'none'
VERSIONS = dict(python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
                torch_geometric=torch_geometric.__version__, sklearn=sklearn.__version__,
                numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__)
try:
    import lightgbm as lgb
    VERSIONS['lightgbm'] = lgb.__version__
except Exception:
    lgb = None
try:
    import imblearn
    VERSIONS['imbalanced_learn'] = imblearn.__version__
except Exception:
    imblearn = None
print(f'device={device} ({GPU_NAME})  QUICK={QUICK}  seeds={SEEDS}  HIDDEN={HIDDEN}  EPOCHS={EPOCHS}')
print(VERSIONS)
if device.type != 'cuda':
    print('WARNING: no GPU found. In Kaggle: Settings → Accelerator → GPU, then restart the session.')

def time_left():
    return TIME_BUDGET_H * 3600 - (time.time() - T_START)

def safe(fn, *a, **k):
    try:
        return fn(*a, **k)
    except Exception:
        traceback.print_exc(); return None
    finally:
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        gc.collect()

def _sync():
    if device.type == 'cuda':
        torch.cuda.synchronize()

ROOTS = [os.environ.get('DATA_DIR', './data'), '/kaggle/input']

def find_files(pattern):
    out = []
    for r in ROOTS:
        if os.path.isdir(r):
            out += glob.glob(os.path.join(r, '**', pattern), recursive=True)
    return sorted(set(out))

# %%
# ═══ INSDN LOADER (same as Tables 4–7, plus raw endpoints and timestamps) ════
_RFC1918 = [ipaddress.ip_network(c) for c in ('10.0.0.0/8', '172.16.0.0/12', '192.168.0.0/16')]

def _internal(ip):
    try:
        a = ipaddress.ip_address(ip)
        return any(a in n for n in _RFC1918)
    except Exception:
        return False

def _num(s, default=0.0):
    return pd.to_numeric(s, errors='coerce').replace([np.inf, -np.inf], np.nan).fillna(default)

def _parse_ts(s):
    s = s.astype(str).str.strip()
    try:
        t = pd.to_datetime(s, errors='coerce', dayfirst=True, format='mixed')
    except (TypeError, ValueError):
        t = pd.to_datetime(s, errors='coerce', dayfirst=True)
    ok = t.notna().values
    ns = np.full(len(t), np.iinfo(np.int64).min, dtype=np.int64)
    ns[ok] = t[ok].values.astype('datetime64[ns]').astype(np.int64)
    return ns, ok

def load_insdn():
    fs = [f for f in find_files('*.csv') if os.path.basename(f).lower() in
          ('normal_data.csv', 'ovs.csv', 'metasploitable-2.csv')]
    fs = list({os.path.basename(f).lower(): f for f in fs}.values())
    if len(fs) < 3:
        print('InSDN not found.'); return None
    frames, counts = [], []
    for f in fs:                                          # same file order as the original script
        with open(f, 'rb') as fh:
            n_lines = sum(1 for _ in fh)
        d = pd.read_csv(f, on_bad_lines='skip', low_memory=False)
        counts.append(dict(file=os.path.basename(f), path=f, text_lines_incl_header=n_lines, rows_parsed=len(d)))
        frames.append(d)
    raw = pd.concat(frames, ignore_index=True)
    raw.columns = raw.columns.str.strip()
    raw['Label'] = raw['Label'].astype(str).str.strip().str.replace(r'\s+', '', regex=True)
    labels_before = raw['Label'].value_counts()
    proto = raw['Protocol'].astype(str).str.strip().str.upper().map(
        {'6': 'TCP', 'TCP': 'TCP', '17': 'UDP', 'UDP': 'UDP', '1': 'ICMP', 'ICMP': 'ICMP'}).fillna('OTHER')
    fwd, bwd = _num(raw['Tot Fwd Pkts']), _num(raw['Tot Bwd Pkts'])
    tf, tb = _num(raw['TotLen Fwd Pkts']), _num(raw['TotLen Bwd Pkts'])
    dur = _num(raw['Flow Duration'])
    flows = np.maximum(1, _num(raw.get('Subflow Fwd Pkts', 1), 1))
    pk, by = fwd + bwd, tf + tb
    df = pd.DataFrame({
        'dt': np.maximum(1, dur), 'switch': 1.0, 'pktcount': pk, 'bytecount': by, 'dur': dur, 'tot_dur': dur,
        'flows': flows, 'packetins': _num(raw.get('Fwd PSH Flags', 0)) + _num(raw.get('Bwd PSH Flags', 0)),
        'pktperflow': pk / flows, 'byteperflow': by / flows, 'pktrate': _num(raw.get('Flow Pkts/s', 0)),
        'Pairflow': 0.0, 'port_no': _num(raw['Dst Port']), 'tx_bytes': tf, 'rx_bytes': tb,
        'tx_kbps': _num(raw.get('Fwd Pkts/s', 0)), 'rx_kbps': _num(raw.get('Bwd Pkts/s', 0)),
        'tot_kbps': _num(raw.get('Flow Byts/s', 0)) / 1000.0})
    for c, a, b in [('tx_rx_ratio', 'tx_bytes', 'rx_bytes'), ('bytes_per_pkt', 'bytecount', 'pktcount'),
                    ('pkt_flow_ratio', 'pktcount', 'flows'), ('byte_flow_ratio', 'bytecount', 'flows'),
                    ('kbps_ratio', 'tx_kbps', 'rx_kbps'), ('pkt_rate_norm', 'pktrate', 'dur'),
                    ('byte_rate', 'bytecount', 'dur'), ('tx_per_flow', 'tx_bytes', 'flows'),
                    ('rx_per_flow', 'rx_bytes', 'flows'), ('psh_ratio', 'packetins', 'pktcount')]:
        df[c] = df[a] / (df[b].abs() + 1.0)
    for p in ('TCP', 'UDP', 'ICMP'):
        df[f'proto_{p}'] = (proto == p).astype(float)
    NF = ['dt', 'switch', 'pktcount', 'bytecount', 'flows', 'packetins', 'pktperflow', 'byteperflow', 'pktrate',
          'Pairflow', 'tx_bytes', 'rx_bytes', 'tx_kbps', 'rx_kbps', 'tot_kbps', 'port_no']
    EF = ['dt', 'pktcount', 'bytecount', 'dur', 'tot_dur', 'flows', 'packetins', 'pktperflow', 'byteperflow',
          'pktrate', 'Pairflow', 'port_no', 'tx_bytes', 'rx_bytes', 'tx_kbps', 'rx_kbps', 'tot_kbps',
          'tx_rx_ratio', 'bytes_per_pkt', 'pkt_flow_ratio', 'byte_flow_ratio', 'kbps_ratio', 'pkt_rate_norm',
          'byte_rate', 'tx_per_flow', 'rx_per_flow', 'psh_ratio', 'proto_TCP', 'proto_UDP', 'proto_ICMP']
    src = raw['Src IP'].astype(str).to_numpy(dtype=object)
    dst = raw['Dst IP'].astype(str).to_numpy(dtype=object)
    proto_v = proto.to_numpy(dtype=object)
    port_v = df['port_no'].astype(np.int64).astype(str).to_numpy(dtype=object)
    if 'Timestamp' in raw:
        ts, ts_ok = _parse_ts(raw['Timestamp'])
    else:
        ts, ts_ok = None, None
    y_raw = raw['Label'].values
    keep = (pd.Series(y_raw).map(pd.Series(y_raw).value_counts()) >= 10).values   # classes with >= 10 flows
    df, y_raw = df[keep].reset_index(drop=True), np.asarray(y_raw)[keep]
    classes, y = np.unique(y_raw, return_inverse=True)
    return dict(name='InSDN', df=df, y=y.astype(np.int64), classes=classes, NF=NF, w='dt', EF=EF,
                stats=['mean', 'max', 'min', 'std', 'sum'], src=src[keep], dst=dst[keep], proto=proto_v[keep],
                port=port_v[keep], ts=None if ts is None else ts[keep], ts_ok=None if ts_ok is None else ts_ok[keep],
                counts=counts, labels_before=labels_before, n_dropped=int((~keep).sum()))


def load_unsw_labels():
    """Original UNSW-NB15 loader up to the labels (enough for per-class split support)."""
    fs = [f for f in find_files('*.csv') if ('training-set' in os.path.basename(f).lower()
                                             or 'testing-set' in os.path.basename(f).lower())]
    fs = list({os.path.basename(f).lower(): f for f in fs}.values())
    if not fs:
        print('UNSW-NB15 not found, skipping.'); return None
    raw = pd.concat((pd.read_csv(f, low_memory=False) for f in fs), ignore_index=True)
    raw.columns = raw.columns.str.strip().str.lower()
    raw['attack_cat'] = raw['attack_cat'].astype(str).str.strip().replace({'nan': 'Normal', '': 'Normal'})
    y_raw = raw['attack_cat'].values
    keep = (pd.Series(y_raw).map(pd.Series(y_raw).value_counts()) >= 10).values
    classes, y = np.unique(np.asarray(y_raw)[keep], return_inverse=True)
    return dict(name='UNSW-NB15', y=y.astype(np.int64), classes=classes)


def load_cicids():
    """Original CICIDS2017 loader (benign capped at 300k with random_state=42), plus endpoint columns."""
    fs, fs_ip = [], []
    for f in find_files('*.csv'):
        b = os.path.basename(f).lower()
        if b in ('normal_data.csv', 'ovs.csv', 'metasploitable-2.csv') or 'unsw' in f.lower() or 'nf-' in b \
                or b.startswith('rev2_'):
            continue
        try:
            h = [c.strip() for c in pd.read_csv(f, nrows=0, encoding='latin1').columns]
        except Exception:
            continue
        if 'Label' in h and ('Destination Port' in h or 'Dst Port' in h) and ('Flow Duration' in h):
            (fs_ip if ('Source IP' in h or 'Src IP' in h) else fs).append(f)
    fs = fs_ip or fs
    if not fs:
        print('CICIDS2017 not found, skipping.'); return None
    print(f'  CICIDS2017: {len(fs)} files ({"with IP columns" if fs_ip else "no IP columns"})')
    raw = pd.concat((pd.read_csv(f, low_memory=False, encoding='latin1') for f in fs), ignore_index=True)
    raw.columns = raw.columns.str.strip()
    raw['Label'] = raw['Label'].astype(str).str.replace(r'\s+', ' ', regex=True).str.strip()
    raw = raw[~raw['Label'].isin(['', 'nan', 'Label'])]
    ben = raw['Label'].str.upper() == 'BENIGN'
    if ben.sum() > 300_000:
        raw = pd.concat([raw[ben].sample(300_000, random_state=42), raw[~ben]])
    raw = raw.reset_index(drop=True)
    pick = lambda *cs: next((c for c in cs if c in raw), None)
    cols = {'fwd': pick('Total Fwd Packets', 'Tot Fwd Pkts'), 'bwd': pick('Total Backward Packets', 'Tot Bwd Pkts'),
            'lf': pick('Total Length of Fwd Packets', 'TotLen Fwd Pkts'),
            'lb': pick('Total Length of Bwd Packets', 'TotLen Bwd Pkts'), 'dur': 'Flow Duration',
            'bps': pick('Flow Bytes/s', 'Flow Byts/s'), 'pps': pick('Flow Packets/s', 'Flow Pkts/s'),
            'fps': pick('Fwd Packets/s', 'Fwd Pkts/s'), 'bwps': pick('Bwd Packets/s', 'Bwd Pkts/s'),
            'fh': pick('Fwd Header Length'), 'bh': pick('Bwd Header Length'),
            'pm': pick('Packet Length Mean', 'Pkt Len Mean'), 'ps': pick('Packet Length Std', 'Pkt Len Std'),
            'im': pick('Flow IAT Mean'), 'is': pick('Flow IAT Std'), 'port': pick('Destination Port', 'Dst Port')}
    g = lambda k: _num(raw[cols[k]]) if cols[k] else pd.Series(0.0, index=raw.index)
    df = pd.DataFrame({k: g(k) for k in cols})
    for fl in ('FIN', 'SYN', 'RST', 'PSH', 'ACK'):
        c = pick(f'{fl} Flag Count', f'{fl} Flag Cnt')
        df[fl.lower()] = _num(raw[c]) if c else 0.0
    df['pktcount'], df['bytecount'] = df['fwd'] + df['bwd'], df['lf'] + df['lb']
    pc = pick('Protocol')
    proto = _num(raw[pc]).astype(int).astype(str).to_numpy(dtype=object) if pc else np.full(len(raw), '0', dtype=object)
    NF = ['pktcount', 'bytecount', 'dur', 'pps', 'lf', 'lb', 'fps', 'bwps', 'bps', 'fh', 'bh', 'pm', 'ps', 'port']
    EF = list(df.columns)
    sip, dip = pick('Source IP', 'Src IP'), pick('Destination IP', 'Dst IP')
    fb_src = fb_dst = None
    if sip and dip:
        src = raw[sip].astype(str).to_numpy(dtype=object); dst = raw[dip].astype(str).to_numpy(dtype=object)
        print('  CICIDS2017: IP columns detected -> IP_PROTO nodes')
    else:                                                 # original fallback key (MachineLearningCVE release)
        def _pg(p):
            p = int(p)
            return {80: 'HTTP', 443: 'HTTPS', 22: 'SSH', 21: 'FTP', 25: 'SMTP', 53: 'DNS'}.get(
                p, f'SYS_{p}' if p < 1024 else (f'REG_{(p // 100) * 100}' if p < 5000 else f'DYN_{(p // 1000) * 1000}'))
        pb = pd.cut(df['pps'], bins=5, labels=['vlow', 'low', 'mid', 'high', 'vhigh']).astype(str).to_numpy(dtype=object)
        pg = np.array([_pg(p) for p in df['port'].values], dtype=object)
        fb_src, fb_dst = pb, pg
        src = dst = np.full(len(raw), '', dtype=object)
        print('  CICIDS2017: No IP columns -> fallback composite key (pktrate bin / port group)')
    y_raw = raw['Label'].values
    keep = (pd.Series(y_raw).map(pd.Series(y_raw).value_counts()) >= 10).values
    df, y_raw = df[keep].reset_index(drop=True), np.asarray(y_raw)[keep]
    classes, y = np.unique(y_raw, return_inverse=True)
    return dict(name='CICIDS2017', df=df, y=y.astype(np.int64), classes=classes, NF=NF, w='dur', EF=EF,
                stats=['mean', 'max', 'min', 'sum'], src=src[keep], dst=dst[keep], proto=proto[keep],
                port=df['port'].astype(np.int64).astype(str).to_numpy(dtype=object), ts=None, ts_ok=None,
                has_ip=bool(sip and dip), fb_src=None if fb_src is None else fb_src[keep],
                fb_dst=None if fb_dst is None else fb_dst[keep])

# %%
# ═══ NODE KEYS, SPLITS, INDUCTIVE GRAPH (same computations as Tables 4–7) ════
def _ext16(ip):
    return ip if _internal(ip) else 'ext_' + '.'.join(ip.split('.')[:2])

_REMAP = {}
def remap_ips(D, seed):
    """Literal 'IPs randomly remapped' control: every address gets a random pseudonym, the same one in training,
    validation and test. Internal hosts get random 10.x.y.z addresses (so their /24 grouping is destroyed);
    external /16 prefixes are remapped as units to random public prefixes. The set of graph nodes is unchanged."""
    k = (D['name'], seed)
    if k in _REMAP:
        return _REMAP[k]
    rng = np.random.RandomState(5000 + seed)
    ips = np.unique(np.r_[D['src'], D['dst']])
    internal = [ip for ip in ips if _internal(ip)]
    external = [ip for ip in ips if not _internal(ip)]
    codes = rng.choice(256 * 256 * 254, size=len(internal), replace=False)
    m = {ip: f'10.{c // (256 * 254)}.{(c // 254) % 256}.{c % 254 + 1}' for ip, c in zip(internal, codes)}
    prefixes = sorted({'.'.join(ip.split('.')[:2]) for ip in external})
    pool = [f'{a}.{b}' for a in range(1, 224) for b in range(256)
            if not (a in (10, 127) or (a == 172 and 16 <= b <= 31) or (a == 192 and b == 168))]
    if len(pool) < len(prefixes):                        # very many external prefixes: permute them among themselves
        pool = list(prefixes)
    pick = rng.choice(len(pool), size=len(prefixes), replace=False)
    pm = {p: pool[i] for p, i in zip(prefixes, pick)}
    for ip in external:
        parts = ip.split('.')
        m[ip] = pm['.'.join(parts[:2])] + '.' + '.'.join(parts[2:]) if len(parts) == 4 else ip
    _REMAP[k] = m
    return m

def make_keys(D, key, drop_port=False, remap=None):
    """paper: IP_PROTO_PORT_SWITCH (original 'paper' scope); ip: internal IP or external /16 (original 'ip' scope);
    noip: no address at all (source = protocol, destination = protocol + port).
    CICIDS2017 has a single key, IP_PROTO, as in the original code. remap = seed of a random IP remapping."""
    src, dst, proto, port = D['src'], D['dst'], D['proto'], D['port']
    if remap is not None:
        m = remap_ips(D, remap)
        src = np.array([m[i] for i in src], dtype=object); dst = np.array([m[i] for i in dst], dtype=object)
    if D['name'] == 'CICIDS2017':
        if D.get('has_ip', True):
            return src + '_' + proto, dst + '_' + proto
        dst_part = np.full(len(proto), 'ANY', dtype=object) if drop_port else D['fb_dst']   # port group is in the key
        return D['fb_src'] + '_proto' + proto, dst_part + '_proto' + proto
    if key == 'paper':
        tail = ('_' + proto + '_1') if drop_port else ('_' + proto + '_' + port + '_1')
        return src + tail, dst + tail
    if key == 'ip':
        m = {ip: _ext16(ip) for ip in np.unique(np.r_[src, dst])}
        return np.array([m[i] for i in src], dtype=object), np.array([m[i] for i in dst], dtype=object)
    if key == 'noip':
        return 'S|' + proto, ('D|' + proto) if drop_port else ('D|' + proto + '_' + port)
    raise ValueError(key)

def subnet_of(key):
    if key == 'noip':
        return lambda k: k.split('|')[1].split('_')[0]
    def subnet_fn(k):                                     # original InSDN subnet_fn
        ip = k.split('_')[0] if not k.startswith('ext_') else k
        return ('extsub_' + k[4:].split('.')[0]) if k.startswith('ext_') else '.'.join(ip.split('.')[:3])
    return subnet_fn

def slog(a):
    a = np.asarray(a, np.float64)
    return np.sign(a) * np.log1p(np.abs(a))

def splits_for(D, seed):                                  # original flow-stratified 64/16/20 split
    idx = np.arange(len(D['y']))
    tr, tmp = train_test_split(idx, test_size=0.36, random_state=seed, stratify=D['y'])
    va, te = train_test_split(tmp, test_size=0.556, random_state=seed, stratify=D['y'][tmp])
    return tr, va, te

def build_cell2(D, sp, key='paper', drop=(), shuffle_subnet=False, shuffle_seed=0, remap=None):
    """Original build_cell(D, sp, 0, 0, scope=key). Scalers and node table are fitted on training flows only;
    endpoints not seen in training map to node 0 (UNK, zero vector) and subnet 0 ('unknown')."""
    y = D['y']
    tr, va, te = sp
    fit = tr
    ks, kd = make_keys(D, key, drop_port=('port_no' in drop) or ('port' in drop), remap=remap)
    NF = [c for c in D['NF'] if c not in drop]
    EF = [c for c in D['EF'] if c not in drop]
    fn = slog(D['df'][NF].values); fe = slog(D['df'][EF].values)
    fn = StandardScaler().fit(fn[fit]).transform(fn)
    E = np.nan_to_num(StandardScaler().fit(fe[fit]).transform(fe)).astype(np.float32)
    w = D['df'][D['w']].values.astype(np.float64).clip(min=0) + 1e-8
    K = np.r_[ks[fit], kd[fit]]
    codes, uniq = pd.factorize(K)
    W = np.r_[w[fit], w[fit]]
    Wn = W / np.bincount(codes, weights=W)[codes]
    V = pd.DataFrame(np.r_[fn[fit], fn[fit]] * Wn[:, None])
    agg = V.groupby(codes).agg(D['stats']).fillna(0.0).values
    agg = np.nan_to_num(StandardScaler().fit_transform(agg)).astype(np.float32)
    X = np.zeros((len(uniq) + 1, agg.shape[1]), np.float32); X[1:] = agg      # id 0 = UNK
    k2i = pd.Series(np.arange(1, len(uniq) + 1), index=uniq)
    sid = k2i.reindex(ks).fillna(0).astype(np.int64).values
    did = k2i.reindex(kd).fillna(0).astype(np.int64).values
    sfn = subnet_of(key)
    sub_keys = ['unknown'] + [sfn(str(k)) for k in uniq]
    sub = pd.factorize(pd.Series(sub_keys))[0].astype(np.int64)
    if shuffle_subnet:                                    # control: random subnet membership, same group sizes
        r = np.random.RandomState(1000 + shuffle_seed); sub[1:] = sub[1:][r.permutation(len(sub) - 1)]
    unk = float(((sid[te] == 0) | (did[te] == 0)).mean())
    return dict(X=X, E=E, sid=sid, did=did, sub=sub, y=y, tr=tr, va=va, te=te, n_nodes=len(uniq),
                n_sub=len(set(sub_keys)), key=key, unk_rate_test=unk)

def feats(C, view, idx):
    if view == 'edge':
        return C['E'][idx]
    return np.hstack([C['E'][idx], C['X'][C['sid'][idx]], C['X'][C['did'][idx]]])

# %%
# ═══ MODELS: original classes + plain variants for the ablation ═══
class GCTLayerResNorm(nn.Module):                         # unchanged
    def __init__(self, i_n, i_e, o):
        super().__init__()
        self.node_proj, self.edge_proj = Linear(i_n, o), Linear(i_e, o)
        self._attn = nn.Sequential(Linear(3 * o, 1, bias=False), nn.LeakyReLU(0.2))
        self._edge_update = nn.Sequential(Linear(3 * o, o), nn.ReLU())
        self._res_node = Linear(i_n, o) if i_n != o else nn.Identity()
        self._res_edge = Linear(i_e, o) if i_e != o else nn.Identity()
        self._norm_node, self._norm_edge = nn.LayerNorm(o), nn.LayerNorm(o)

    def forward(self, x, ei, ea):
        xp, ep = self.node_proj(x), self.edge_proj(ea)
        r, c = ei; xi, xj = xp[r], xp[c]
        a = pyg_softmax(self._attn(torch.cat([xi, xj, ep], -1)), r, num_nodes=xp.size(0))
        xo = torch.zeros_like(xp).index_add_(0, r, a * (xj + ep))
        return (self._norm_node(F.relu(xo) + self._res_node(x)),
                self._norm_edge(self._edge_update(torch.cat([xi, xj, ep], -1)) + self._res_edge(ea)))


class GCTLayerPlain(nn.Module):                           # same layer without residual paths and LayerNorm
    def __init__(self, i_n, i_e, o):
        super().__init__()
        self.node_proj, self.edge_proj = Linear(i_n, o), Linear(i_e, o)
        self._attn = nn.Sequential(Linear(3 * o, 1, bias=False), nn.LeakyReLU(0.2))
        self._edge_update = nn.Sequential(Linear(3 * o, o), nn.ReLU())

    def forward(self, x, ei, ea):
        xp, ep = self.node_proj(x), self.edge_proj(ea)
        r, c = ei; xi, xj = xp[r], xp[c]
        a = pyg_softmax(self._attn(torch.cat([xi, xj, ep], -1)), r, num_nodes=xp.size(0))
        xo = torch.zeros_like(xp).index_add_(0, r, a * (xj + ep))
        return F.relu(xo), self._edge_update(torch.cat([xi, xj, ep], -1))


class GCTLayerResOnly(GCTLayerResNorm):                    # residual paths, no LayerNorm
    def __init__(self, i_n, i_e, o):
        super().__init__(i_n, i_e, o)
        self._norm_node, self._norm_edge = nn.Identity(), nn.Identity()


class GCTLayerNormOnly(GCTLayerResNorm):                   # LayerNorm, no residual paths
    def __init__(self, i_n, i_e, o):
        super().__init__(i_n, i_e, o)
        self._res_node = self._res_edge = None

    def forward(self, x, ei, ea):
        xp, ep = self.node_proj(x), self.edge_proj(ea)
        r, c = ei; xi, xj = xp[r], xp[c]
        a = pyg_softmax(self._attn(torch.cat([xi, xj, ep], -1)), r, num_nodes=xp.size(0))
        xo = torch.zeros_like(xp).index_add_(0, r, a * (xj + ep))
        return (self._norm_node(F.relu(xo)), self._norm_edge(self._edge_update(torch.cat([xi, xj, ep], -1))))


class EdgeAwareLSTMResNorm(MessagePassing):               # unchanged
    def __init__(self, n_in, e_in, H):
        super().__init__(aggr='add')
        self.node_proj, self.edge_proj = Linear(n_in, H), Linear(e_in, H)
        self.rnn, self._norm = LSTM(H, H), nn.LayerNorm(H)

    def forward(self, x, ei, ea):
        return self.propagate(ei, x=self.node_proj(x), edge_attr=self.edge_proj(ea))

    def message(self, x_j, edge_attr):
        return torch.tanh(x_j + edge_attr)

    def update(self, aggr, x):
        o, _ = self.rnn(aggr.unsqueeze(0))
        return self._norm(o.squeeze(0) + x)


class EdgeAwareLSTMPlain(MessagePassing):                 # same layer without residual and LayerNorm
    def __init__(self, n_in, e_in, H):
        super().__init__(aggr='add')
        self.node_proj, self.edge_proj = Linear(n_in, H), Linear(e_in, H)
        self.rnn = LSTM(H, H)

    def forward(self, x, ei, ea):
        return self.propagate(ei, x=self.node_proj(x), edge_attr=self.edge_proj(ea))

    def message(self, x_j, edge_attr):
        return torch.tanh(x_j + edge_attr)

    def update(self, aggr):
        o, _ = self.rnn(aggr.unsqueeze(0))
        return o.squeeze(0)


class SubnetAggregation(nn.Module):                       # unchanged
    def __init__(self, H):
        super().__init__()
        self.subnet_gnn = nn.Sequential(Linear(H, H), nn.GELU(), nn.LayerNorm(H), Linear(H, H), nn.LayerNorm(H))
        self.broadcast = nn.Sequential(Linear(2 * H, H), nn.GELU(), nn.LayerNorm(H))

    def forward(self, x, n2s):
        ns = int(n2s.max()) + 1
        se = x.new_zeros(ns, x.size(1)).index_add_(0, n2s, x)
        cnt = x.new_zeros(ns, 1).index_add_(0, n2s, x.new_ones(x.size(0), 1))
        return self.broadcast(torch.cat([x, self.subnet_gnn(se / (cnt + 1e-8))[n2s]], -1))


class DHierV(nn.Module):
    """Original DHier when rn=True, sa=True, lstm='rn' (same submodules, same creation order)."""
    def __init__(self, nd, ed, H, C, rn=True, sa=True, lstm='rn'):
        super().__init__()
        L = {True: GCTLayerResNorm, False: GCTLayerPlain, 'res': GCTLayerResOnly, 'norm': GCTLayerNormOnly}[rn]
        self.l1, self.l2 = L(nd, ed, H), L(H, H, H)
        self.sa = SubnetAggregation(H) if sa else None
        self.lstm = {'rn': EdgeAwareLSTMResNorm, 'plain': EdgeAwareLSTMPlain}[lstm](H, H, H) if lstm != 'none' else None
        self.clf = nn.Sequential(Linear(2 * H, H), nn.ReLU(), nn.Dropout(0.3), Linear(H, H // 2), nn.ReLU(),
                                 Linear(H // 2, C))

    def forward(self, x, ei, ea, n2s):
        x, ea = self.l1(x, ei, ea)
        if self.sa is not None:
            x = self.sa(x, n2s)
        x, ea = self.l2(x, ei, ea)
        if self.lstm is not None:
            x = self.lstm(x, ei, ea)
        return self.clf(torch.cat([x[ei[0]], ea], -1))


class EGraphSAGE(nn.Module):
    """E-GraphSAGE (Lo et al., 2022): node states start as ones; each layer concatenates a node's state with the
    mean of its incident edge features; the flow embedding is [z_src || z_dst]. Node tables and subnets are not used."""
    def __init__(self, nd, ed, H, C, K=2, dropout=0.2):
        super().__init__()
        self.ed = ed
        dims = [ed] + [H] * K
        self.W = nn.ModuleList([Linear(dims[k] + ed, dims[k + 1]) for k in range(K)])
        self.drop = nn.Dropout(dropout)
        self.clf = Linear(2 * H, C)

    def forward(self, x, ei, ea, n2s):
        N, s, d = x.size(0), ei[0], ei[1]
        idx = torch.cat([s, d]); val = torch.cat([ea, ea])
        agg = ea.new_zeros(N, ea.size(1)).index_add_(0, idx, val)
        cnt = ea.new_zeros(N, 1).index_add_(0, idx, ea.new_ones(len(idx), 1))
        hN = agg / cnt.clamp(min=1.0)
        h = ea.new_ones(N, self.ed)
        for W in self.W:
            h = self.drop(F.relu(W(torch.cat([h, hN], -1))))
        return self.clf(torch.cat([h[s], h[d]], -1))


VARIANTS = {
    'V1': dict(rn=False, sa=False, lstm='plain'),         # plain GCT baseline
    'V2': dict(rn=True,  sa=False, lstm='plain'),         # + ResNorm in GCT layers
    'V2r': dict(rn='res',  sa=False, lstm='plain'),       # + residual connections only
    'V2n': dict(rn='norm', sa=False, lstm='plain'),       # + LayerNorm only
    'V3': dict(rn=False, sa=True,  lstm='plain'),         # + SubnetAgg only
    'V4': dict(rn=True,  sa=True,  lstm='plain'),         # + ResNorm + SubnetAgg
    'V5': dict(rn=True,  sa=True,  lstm='rn'),            # full D-Hierarchical (Tables 4-7)
    'V6': dict(rn=True,  sa=False, lstm='rn'),            # full without SubnetAgg
    'V7': dict(rn=True,  sa=True,  lstm='none'),          # full without EdgeLSTM
}
VARIANT_NAMES = {'V1': 'GCT baseline', 'V2': 'GCT+ResNorm', 'V2r': 'GCT+Residual', 'V2n': 'GCT+LayerNorm', 'V3': 'GCT+SubnetAgg', 'V4': 'GCT+ResNorm+SubnetAgg',
                 'V5': 'D-Hierarchical', 'V6': 'D-Hier w/o SubnetAgg', 'V7': 'D-Hier w/o EdgeLSTM',
                 'EGS': 'E-GraphSAGE'}
KEY_NAMES = {'paper': 'IP+Proto+Port key', 'ip': 'IP key', 'noip': 'IP-free key'}

def make_model(variant, nd, ed, H, nC):
    if variant == 'EGS':
        return EGraphSAGE(nd, ed, H, nC)
    return DHierV(nd, ed, H, nC, **VARIANTS[variant])

def count_params(m):
    return int(sum(p.numel() for p in m.parameters()))


class FocalLoss(nn.Module):
    def __init__(self, gamma, alpha):
        super().__init__()
        self.gamma, self.alpha = gamma, alpha

    def forward(self, logits, y):
        logp = F.log_softmax(logits.float(), 1).gather(1, y[:, None]).squeeze(1)
        return (-self.alpha[y] * (1.0 - logp.exp()) ** self.gamma * logp).mean()

# %%
# ═══ METRICS AND VALIDATION CALIBRATION (unchanged) ═══════════════
def _f1_vec(yt, p, nC):
    cm = np.bincount(yt * nC + p, minlength=nC * nC).reshape(nC, nC)
    tp = np.diag(cm).astype(float); fp = cm.sum(0) - tp; fn = cm.sum(1) - tp
    prec = np.divide(tp, tp + fp, out=np.zeros(nC), where=(tp + fp) > 0)
    rec = np.divide(tp, tp + fn, out=np.zeros(nC), where=(tp + fn) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(nC), where=(prec + rec) > 0)
    return f1, prec, rec, cm.sum(1)

def metrics(yt, p, nC):
    f1, pr, rc, sup = _f1_vec(yt, p, nC)
    present = sup > 0
    big = sup >= MIN_SUPPORT
    return dict(macro_f1=f1[present].mean(), macro_f1_ge10=f1[big].mean() if big.any() else np.nan,
                macro_p=pr[present].mean(), macro_r=rc[present].mean(), acc=float((yt == p).mean()), per_class=f1)

def calibrate(Pva, yva, nC):
    """Per-class additive log-probability offset, coordinate ascent on validation Macro-F1."""
    L = np.log(Pva + 1e-9); b = np.zeros(nC)
    best = _f1_vec(yva, (L + b).argmax(1), nC)[0].mean()
    for _ in range(CAL_ROUNDS):
        improved = False
        for c in range(nC):
            for v in CAL_GRID:
                bb = b.copy(); bb[c] = v
                f = _f1_vec(yva, (L + bb).argmax(1), nC)[0].mean()
                if f > best + 1e-9:
                    best, b, improved = f, bb, True
        if not improved:
            break
    return b, best

def score_both(name, Pva, Pte, C, nC, extra):
    yva, yte = C['y'][C['va']], C['y'][C['te']]
    b, vcal = calibrate(Pva, yva, nC)
    vraw = _f1_vec(yva, Pva.argmax(1), nC)[0].mean()
    rows = []
    for tag, P, vf in (('raw', Pte, vraw), ('cal', np.log(Pte + 1e-9) + b, vcal)):
        m = metrics(yte, P.argmax(1), nC)
        rows.append(dict(model=name, calib=tag, val_macro_f1=vf, bias=' '.join(f'{x:+.2f}' for x in b)
                         if tag == 'cal' else '', **extra, **m))
    return rows

# %%
# ═══ GNN TRAINING (original loop) + inference probes ══════════════
def gnn_fit2(C, seed, variant, loss='ce', sampler='none', probes=False, order=False, ckpt=None):
    """Same as the original gnn_fit for loss='ce', sampler='none'. Mini-batches are random sets of 512 training
    flows; each batch forms a subgraph of the endpoints those flows touch. Early stopping on validation Macro-F1."""
    t0 = time.time()
    torch.manual_seed(seed); np.random.seed(seed)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    X = torch.tensor(C['X'], device=device); E = torch.tensor(C['E'], device=device)
    S = torch.tensor(C['sid'], device=device); Dd = torch.tensor(C['did'], device=device)
    SUB = torch.tensor(C['sub'], device=device); Y = torch.tensor(C['y'], device=device)
    nC = len(D['classes'])
    model = make_model(variant, X.shape[1], E.shape[1], HIDDEN, nC).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=LR / 100)
    cnt = np.bincount(C['y'][C['tr']], minlength=nC).astype(np.float64)
    cw = np.sqrt(cnt.sum() / np.maximum(cnt, 1.0)); cw = cw / cw[cnt > 0].mean()     # inverse-sqrt frequency
    cw_t = torch.tensor(cw, dtype=torch.float32, device=device)
    crit = {'wce': lambda: nn.CrossEntropyLoss(weight=cw_t), 'focal': lambda: FocalLoss(2.0, cw_t)}.get(
        loss, lambda: nn.CrossEntropyLoss())()
    p_tr = None
    if sampler == 'sqrt':                                 # class-balanced (inverse-sqrt) sampling with replacement
        p_tr = (1.0 / np.sqrt(np.maximum(cnt, 1.0)))[C['y'][C['tr']]]; p_tr = p_tr / p_tr.sum()

    def batch(idx):                                       # original batching
        s, d = S[idx], Dd[idx]
        u, inv = torch.unique(torch.cat([s, d]), return_inverse=True)
        ei = torch.stack([inv[:len(idx)], inv[len(idx):]])
        return model(X[u], ei, E[idx], SUB[u])

    def batch_iso(idx, unk=False):                        # each flow alone: no node or subnet shared across flows
        s, d = S[idx], Dd[idx]
        if unk:                                           # cold start: every endpoint treated as unseen
            s, d = torch.zeros_like(s), torch.zeros_like(d)
        B = len(idx); ar = torch.arange(B, device=device)
        ei = torch.stack([ar, ar + B])
        n2s = torch.cat([ar, torch.where(SUB[s] == SUB[d], ar, ar + B)])
        return model(torch.cat([X[s], X[d]]), ei, E[idx], n2s)

    @torch.no_grad()
    def proba(idx_np, mode='std'):
        model.eval()
        idx_np = np.asarray(idx_np); order_ = None
        if mode.startswith('shuf'):                       # same flows, different batch composition
            order_ = np.random.RandomState(1000 * seed + int(mode[4:])).permutation(len(idx_np))
            idx_np = idx_np[order_]
        f = {'iso': lambda b: batch_iso(b), 'unk_iso': lambda b: batch_iso(b, True)}.get(mode, batch)
        idx = torch.tensor(idx_np, device=device); out = []
        for i in range(0, len(idx), BATCH):
            out.append(torch.softmax(f(idx[i:i + BATCH]).float(), 1).cpu())
        P = torch.cat(out).numpy().astype(np.float64)
        if order_ is not None:
            Q = np.empty_like(P); Q[order_] = P; P = Q
        return P

    @torch.no_grad()
    def order_test(nb=20):                                # permute flows inside a batch; logits must only permute
        model.eval(); gen = torch.Generator(device='cpu'); gen.manual_seed(seed)
        te = torch.tensor(np.asarray(C['te'][:nb * BATCH]), device=device); dmax, agree = 0.0, 1.0
        for i in range(0, len(te), BATCH):
            b = te[i:i + BATCH]
            p1 = torch.softmax(batch(b).float(), 1)
            perm = torch.randperm(len(b), generator=gen).to(device)
            p2 = torch.softmax(batch(b[perm]).float(), 1)
            p2u = torch.empty_like(p2); p2u[perm] = p2
            dmax = max(dmax, (p1 - p2u).abs().max().item())
            agree = min(agree, (p1.argmax(1) == p2u.argmax(1)).float().mean().item())
        return dmax, agree

    g = torch.Generator(device='cpu'); g.manual_seed(seed)
    tr = torch.tensor(C['tr'])
    yva = C['y'][C['va']]
    best, best_ep, best_st, bad, ep_run = -1, 0, None, 0, 0
    t_train = time.time()
    for ep in range(1, EPOCHS + 1):
        ep_run = ep
        model.train()
        if p_tr is not None:
            sel = np.random.RandomState(seed * 1000 + ep).choice(C['tr'], size=len(C['tr']), replace=True, p=p_tr)
            perm = torch.tensor(sel, device=device)
        else:
            perm = tr[torch.randperm(len(tr), generator=g)].to(device)
        for i in range(0, len(perm), BATCH):
            b = perm[i:i + BATCH]
            opt.zero_grad(set_to_none=True)
            crit(batch(b), Y[b]).backward(); opt.step()
        sched.step()
        vf = _f1_vec(yva, proba(C['va']).argmax(1), nC)[0].mean()
        if vf > best:
            best, best_ep, bad = vf, ep, 0
            best_st = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    _sync(); train_s = time.time() - t_train
    model.load_state_dict(best_st)
    if ckpt:
        torch.save(best_st, ckpt)
    _sync(); ti = time.time(); Pte = proba(C['te']); _sync(); inf_s = time.time() - ti
    P = {'std': (proba(C['va']), Pte)}
    if probes:
        for mode in ('iso', 'unk_iso', 'shuf1', 'shuf2'):
            P[mode] = (proba(C['va'], mode), proba(C['te'], mode))
    info = dict(best_ep=best_ep, epochs_run=ep_run, gnn_val_f1=best, n_params=count_params(model),
                train_s=round(train_s, 1), s_per_epoch=round(train_s / max(ep_run, 1), 2),
                infer_ms_per_1k_flows=round(1e6 * inf_s / max(len(C['te']), 1), 3),
                peak_gpu_mem_mb=round(torch.cuda.max_memory_allocated() / 2 ** 20, 1) if device.type == 'cuda' else np.nan,
                unk_rate_test=C['unk_rate_test'], n_nodes=C['n_nodes'], n_subnets=C['n_sub'])
    if order:
        info['order_max_abs_diff'], info['order_argmax_agree'] = order_test()
    info['time_s'] = round(time.time() - t0, 1)
    del model, X, E, S, Dd, SUB, Y
    return P, info

# %%
# ═══ TABULAR AND NEURAL BASELINES ═════════════════════════════════
LGB_PARAMS = dict(n_estimators=LGB_TREES, learning_rate=0.05, num_leaves=63, min_child_samples=10, subsample=0.8,
                  subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, early_stopping_rounds_on_val=50)

def _full_proba(p, cls, nC):
    out = np.zeros((len(p), nC), np.float64); out[:, np.asarray(cls, int)] = p
    return out

def lgb_fit_proba(Xtr, ytr, Xva, yva, Xs, seed, nC):
    """Original settings. On host-disjoint folds a class can be missing from training: then early stopping uses only
    validation flows of classes seen in training (on flow-stratified splits this is all of them, so nothing changes)."""
    seen = np.unique(ytr)
    if len(seen) < 2:                                     # degenerate fold: a single class in training
        return [np.eye(nC)[np.full(len(X), int(seen[0]))] for X in Xs]
    ok = np.isin(yva, seen)
    m = lgb.LGBMClassifier(n_estimators=LGB_TREES, learning_rate=0.05, num_leaves=63, min_child_samples=10,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                           objective='multiclass', num_class=nC, random_state=seed, n_jobs=-1, verbose=-1)
    m.fit(Xtr, ytr, eval_set=[(Xva[ok], yva[ok])], callbacks=[lgb.early_stopping(50, verbose=False)])
    return [_full_proba(m.predict_proba(X, num_iteration=m.best_iteration_), m.classes_, nC) for X in Xs]

def rf_fit_proba(Xtr, ytr, Xs, seed, nC):                 # unchanged
    m = RandomForestClassifier(RF_TREES, n_jobs=-1, random_state=seed).fit(Xtr, ytr)
    return [_full_proba(m.predict_proba(X), m.classes_, nC) for X in Xs]

def svm_fit_proba(Xtr, ytr, Xs, seed, nC):
    m = LinearSVC(C=1.0, dual=False, max_iter=2000, random_state=seed).fit(Xtr, ytr)
    out = []
    for X in Xs:
        z = m.decision_function(X); z = z - z.max(1, keepdims=True); p = np.exp(z); p /= p.sum(1, keepdims=True)
        out.append(_full_proba(p, m.classes_, nC))
    return out

def smote_lgb_fit_proba(Xtr, ytr, Xva, yva, Xs, seed, nC):
    from imblearn.over_sampling import SMOTE
    c = np.bincount(ytr); kmin = int(c[c > 0].min())
    Xr, yr = SMOTE(k_neighbors=max(1, min(5, kmin - 1)), random_state=seed).fit_resample(Xtr, ytr)
    return lgb_fit_proba(Xr, yr, Xva, yva, Xs, seed, nC)


class MLPNet(nn.Module):
    def __init__(self, d, C):
        super().__init__()
        self.f = nn.Sequential(Linear(d, 256), nn.ReLU(), nn.Dropout(0.2), Linear(256, 128), nn.ReLU(), Linear(128, C))

    def forward(self, x):
        return self.f(x)


class CNN1D(nn.Module):
    def __init__(self, d, C):
        super().__init__()
        self.c = nn.Sequential(nn.Conv1d(1, 32, 3, padding=1), nn.ReLU(), nn.Conv1d(32, 64, 3, padding=1), nn.ReLU(),
                               nn.AdaptiveMaxPool1d(1))
        self.o = nn.Sequential(nn.Flatten(), nn.Dropout(0.2), Linear(64, C))

    def forward(self, x):
        return self.o(self.c(x.unsqueeze(1)))


class LSTMSeq(nn.Module):                                 # feature vector read as a length-d sequence
    def __init__(self, d, C):
        super().__init__()
        self.r = nn.LSTM(1, 64, batch_first=True); self.o = Linear(64, C)

    def forward(self, x):
        _, (h, _) = self.r(x.unsqueeze(-1))
        return self.o(h[-1])


def nn_fit_proba(kind, Xtr, ytr, Xva, yva, Xs, seed, nC):
    torch.manual_seed(seed)
    net = {'MLP': MLPNet, 'CNN1D': CNN1D, 'LSTM': LSTMSeq}[kind](Xtr.shape[1], nC).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=LR / 100)
    crit = nn.CrossEntropyLoss()
    Xt = torch.tensor(Xtr, dtype=torch.float32, device=device); Yt = torch.tensor(ytr, device=device)

    @torch.no_grad()
    def pred(Xn):
        net.eval(); out = []
        for i in range(0, len(Xn), 8192):
            out.append(torch.softmax(net(torch.tensor(Xn[i:i + 8192], dtype=torch.float32, device=device)).float(), 1).cpu())
        return torch.cat(out).numpy().astype(np.float64)

    g = torch.Generator(device='cpu'); g.manual_seed(seed)
    best, best_st, bad = -1, None, 0
    for ep in range(1, EPOCHS + 1):
        net.train()
        perm = torch.randperm(len(Xt), generator=g).to(device)
        for i in range(0, len(perm), NN_BATCH):
            b = perm[i:i + NN_BATCH]
            opt.zero_grad(set_to_none=True); crit(net(Xt[b]), Yt[b]).backward(); opt.step()
        sched.step()
        vf = _f1_vec(yva, pred(Xva).argmax(1), nC)[0].mean()
        if vf > best:
            best, bad = vf, 0
            best_st = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    net.load_state_dict(best_st)
    out = [pred(X) for X in Xs]
    del net, Xt, Yt
    return out

# %%
# ═══ RESULT RECORDING (resumable) ═════════════════════════════════
RESUME_ROOT = os.environ.get('REV_RESUME_ROOT', '/kaggle/input')   # earlier outputs attached as input
RUNS_CSV = os.path.join(OUT_DIR, 'rev2_runs.csv')
PC_CSV = os.path.join(OUT_DIR, 'rev2_perclass.csv')
RUN_ROWS, PC_ROWS, DONE = [], [], set()

def _resume():
    rp = [p for p in [RUNS_CSV] + sorted(glob.glob(os.path.join(RESUME_ROOT, '**', 'rev2_runs.csv'), recursive=True)) if os.path.exists(p)]
    pp = [p for p in [PC_CSV] + sorted(glob.glob(os.path.join(RESUME_ROOT, '**', 'rev2_perclass.csv'), recursive=True)) if os.path.exists(p)]
    if not rp:
        return
    runs = pd.concat([pd.read_csv(p) for p in rp], ignore_index=True).drop_duplicates(['run_id', 'calib'], keep='last')
    RUN_ROWS.extend(runs.to_dict('records'))
    DONE.update(runs.loc[runs['mode'] == 'std', 'run_id'].astype(str))
    if pp:
        pc = pd.concat([pd.read_csv(p) for p in pp], ignore_index=True).drop_duplicates(['run_id', 'calib', 'cls'], keep='last')
        PC_ROWS.extend(pc.to_dict('records'))
    print(f'resumed {len(DONE)} finished runs from {rp}')

def save():
    if RUN_ROWS:
        pd.DataFrame(RUN_ROWS).to_csv(RUNS_CSV, index=False)
        pd.DataFrame(PC_ROWS).to_csv(PC_CSV, index=False)

def score(name, Pva, Pte, C, extra):
    nC = len(D['classes'])
    rows = score_both(name, Pva, Pte, C, nC, extra)
    sup_tr = np.bincount(C['y'][C['tr']], minlength=nC); sup_te = np.bincount(C['y'][C['te']], minlength=nC)
    cov = (sup_tr > 0) & (sup_te > 0)                     # classes seen in training and present in test
    common = (np.bincount(D['y'], minlength=nC) >= RARE_MAX) & (sup_te > 0)   # rare classes left out
    for r in rows:
        r['macro_f1_covered'] = float(r['per_class'][cov].mean()) if cov.any() else np.nan
        r['macro_f1_no_rare'] = float(r['per_class'][common].mean()) if common.any() else np.nan
        r['n_cls_test'], r['n_cls_covered'] = int((sup_te > 0).sum()), int(cov.sum())
        r['_sup_te'], r['_sup_tr'] = sup_te, sup_tr
    return rows

def record(rows, run_id, meta):
    for r in rows:
        pc, s_te, s_tr = r.pop('per_class'), r.pop('_sup_te'), r.pop('_sup_tr')
        RUN_ROWS.append(dict(run_id=run_id, **meta, **r))
        for c, f, a, b in zip(D['classes'], pc, s_te, s_tr):
            PC_ROWS.append(dict(run_id=run_id, model=r['model'], calib=r['calib'], **meta, cls=c, f1=float(f),
                                support_test=int(a), support_train=int(b)))
        print(f"  {meta['exp']:<17} {meta['split_type']}{meta['seed']} {r['model']:<48} {r['calib']:<3} "
              f"MacroF1={r['macro_f1']:.4f}  >=10={r['macro_f1_ge10']:.4f}  covered={r['macro_f1_covered']:.4f}  "
              f"val={r['val_macro_f1']:.4f}")

_CELL = {}
def get_cell(tag, sp, key, drop=(), shufsub=False, seed=0, remap=False):
    k = (D['name'], tag, key, tuple(drop), bool(shufsub), bool(remap))
    if k not in _CELL:
        for old in [kk for kk in _CELL if kk[:2] != (D['name'], tag)]:
            del _CELL[old]
        gc.collect()
        _CELL[k] = build_cell2(D, sp, key=key, drop=drop, shuffle_subnet=shufsub, shuffle_seed=seed,
                               remap=seed if remap else None)
    return _CELL[k]

def key_label(key):
    if D['name'] == 'CICIDS2017':
        return 'IP+Proto key' if D.get('has_ip', True) else 'rate-bin/port-group key'
    return KEY_NAMES[key]

def run_gnn(exp, variant, key, split_type, seed, tag, sp, loss='ce', sampler='none', drop=(), shufsub=False,
            probes=False, order=False, ckpt=False, remap=False):
    lossname = loss + ('+' + sampler if sampler != 'none' else '')
    dropname = '+'.join(drop) if drop else 'none'
    rid = f'{D["name"]}|{exp}|{variant}|{key}|{split_type}|{seed}|{lossname}|{dropname}|{int(shufsub)}|{int(remap)}'
    if rid in DONE:
        return
    if time_left() < 0:
        print('  !! time budget reached, skipping', rid); return
    C = get_cell(tag, sp, key, drop, shufsub, seed, remap)
    ck = os.path.join(CKPT_DIR, rid.replace('|', '_').replace('+', 'p') + '.pt') if ckpt else None
    P, info = gnn_fit2(C, seed, variant, loss, sampler, probes, order, ck)
    meta = dict(dataset=D['name'], exp=exp, variant=variant, key=key, split_type=split_type, seed=seed, loss=lossname,
                drop=dropname, shufsub=int(shufsub), remap=int(remap))
    name = f'{VARIANT_NAMES[variant]} | {key_label(key)}' + (' | IPs remapped' if remap else '')
    for mode, (Pva, Pte) in P.items():
        record(score(name if mode == 'std' else f'{name} [{mode}]', Pva, Pte, C, info),
               rid if mode == 'std' else f'{rid}|{mode}', dict(meta, mode=mode))
    DONE.add(rid); save()

def run_tab(exp, model, split_type, seed, tag, sp, view='edge', drop=(), node_key='paper'):
    dropname = '+'.join(drop) if drop else 'none'
    vname = view if view == 'edge' else f'{view}[{node_key}]'
    rid = f'{D["name"]}|{exp}|{model}|{vname}|{split_type}|{seed}|ce|{dropname}|0|0'
    if rid in DONE:
        return
    if time_left() < 0:
        print('  !! time budget reached, skipping', rid); return
    C = get_cell(tag, sp, node_key, drop)
    nC = len(D['classes'])
    tr, va, te = C['tr'], C['va'], C['te']
    Xtr, Xva, Xte = feats(C, view, tr), feats(C, view, va), feats(C, view, te)
    ytr, yva = C['y'][tr], C['y'][va]
    t0 = time.time()
    if model == 'LGBM':
        Pva, Pte = lgb_fit_proba(Xtr, ytr, Xva, yva, [Xva, Xte], seed, nC)
    elif model == 'RF':
        Pva, Pte = rf_fit_proba(Xtr, ytr, [Xva, Xte], seed, nC)
    elif model == 'SVM':
        Pva, Pte = svm_fit_proba(Xtr, ytr, [Xva, Xte], seed, nC)
    elif model == 'SMOTE+LGBM':
        Pva, Pte = smote_lgb_fit_proba(Xtr, ytr, Xva, yva, [Xva, Xte], seed, nC)
    else:
        Pva, Pte = nn_fit_proba(model, Xtr, ytr, Xva, yva, [Xva, Xte], seed, nC)
    info = dict(time_s=round(time.time() - t0, 1))
    meta = dict(dataset=D['name'], exp=exp, variant=model, key=vname, split_type=split_type, seed=seed, loss='ce',
                drop=dropname, shufsub=0, remap=0, mode='std')
    record(score(f'{model} {vname}', Pva, Pte, C, info), rid, meta)
    DONE.add(rid); save()

_resume()

# %%
# ═══ S0  DATA AND RECORD-COUNT RECONCILIATION ════════════════════
D = safe(load_insdn)
if D is None:
    raise RuntimeError('InSDN CSVs not found: attach the dataset (normal_data.csv, OVS.csv, metasploitable-2.csv).')
nC = len(D['classes'])
print(f"[InSDN] {len(D['y']):,} flows | {nC} classes: " +
      ', '.join(f'{c}={n}' for c, n in zip(D['classes'], np.bincount(D['y']))))
cnt = pd.DataFrame(D['counts'])
cnt['data_lines'] = cnt['text_lines_incl_header'] - 1
cnt['lines_not_parsed'] = cnt['data_lines'] - cnt['rows_parsed']
print(cnt[['file', 'data_lines', 'rows_parsed', 'lines_not_parsed']].to_string(index=False))
print(f"rows parsed: {cnt.rows_parsed.sum():,} | removed by the >=10-flows class filter: {D['n_dropped']:,} | "
      f"used: {len(D['y']):,}")
print('labels before the class filter:', D['labels_before'].to_dict())
rc = [dict(item='file', name=r['file'], value=r['rows_parsed'], note=f"data lines {r['data_lines']}") for _, r in cnt.iterrows()]
rc += [dict(item='total_parsed', name='', value=int(cnt.rows_parsed.sum()), note=''),
       dict(item='removed_by_class_filter', name='', value=D['n_dropped'], note='classes with < 10 flows'),
       dict(item='used', name='', value=len(D['y']), note='')]
rc += [dict(item='label_before_filter', name=k, value=int(v), note='') for k, v in D['labels_before'].items()]
rc += [dict(item='class_used', name=c, value=int(n), note='') for c, n in zip(D['classes'], np.bincount(D['y']))]
for c in ('switch', 'Pairflow', 'port_no', 'packetins'):
    rc.append(dict(item='distinct_values', name=c, value=int(D['df'][c].nunique()), note='feature'))
pd.DataFrame(rc).to_csv(os.path.join(OUT_DIR, 'rev2_record_counts.csv'), index=False)
with open(os.path.join(OUT_DIR, 'rev2_versions.json'), 'w') as fh:
    json.dump(dict(VERSIONS, gpu=GPU_NAME), fh, indent=2)

# %%
# ═══ S1  UNIT TESTS: MESSAGE DIRECTION, ONE-STEP LSTM, EDGE ORDER ═
UNIT = []
def _check(name, ok, detail=''):
    UNIT.append(dict(test=name, passed=bool(ok), detail=detail))
    print(('PASS  ' if ok else 'FAIL  ') + name + (f'  [{detail}]' if detail else ''))

def unit_tests():
    torch.manual_seed(0)
    nd, ed, H = 5, 6, 8
    x, ea = torch.randn(4, nd), torch.randn(3, ed)
    ei = torch.tensor([[0, 0, 3], [1, 2, 1]])             # directed edges 0->1, 0->2, 3->1 (row 0 source, row 1 destination)
    print('toy graph: 4 nodes, directed edges 0->1, 0->2, 3->1')
    gl = GCTLayerResNorm(nd, ed, H).eval()
    with torch.no_grad():
        xp, ep = gl.node_proj(x), gl.edge_proj(ea); r, c = ei
        a = pyg_softmax(gl._attn(torch.cat([xp[r], xp[c], ep], -1)), r, num_nodes=4).squeeze(-1)
        per_src = torch.zeros(4).index_add_(0, r, a)
        xo = torch.zeros_like(xp).index_add_(0, r, a[:, None] * (xp[c] + ep))
    _check('GCT: attention weights sum to 1 over the outgoing edges of each source node',
           torch.allclose(per_src[[0, 3]], torch.ones(2), atol=1e-6), f'sums per node {[round(v, 4) for v in per_src.tolist()]}')
    _check('GCT: messages (x_dst + e) are written to the SOURCE node; nodes 1 and 2 (no outgoing edge) get none',
           bool(xo[[1, 2]].abs().sum() == 0 and xo[[0, 3]].abs().sum() > 0))
    ll = EdgeAwareLSTMResNorm(nd, ed, H).eval()
    with torch.no_grad():
        xq, eq = ll.node_proj(x), ll.edge_proj(ea)
        aggr = torch.zeros_like(xq).index_add_(0, ei[1], torch.tanh(xq[ei[0]] + eq))
        o, _ = ll.rnn(aggr.unsqueeze(0)); manual = ll._norm(o.squeeze(0) + xq)
        out = ll(x, ei, ea)
    _check('EdgeLSTM: messages tanh(x_src + e) are summed at the DESTINATION node, then one LSTM step + residual + LayerNorm',
           torch.allclose(out, manual, atol=1e-6))
    _check('EdgeLSTM: nodes 0 and 3 (no incoming edge) receive a zero aggregated message',
           bool(aggr[[0, 3]].abs().sum() == 0 and aggr[[1, 2]].abs().sum() > 0))
    cell = nn.LSTMCell(H, H)
    with torch.no_grad():
        cell.weight_ih.copy_(ll.rnn.weight_ih_l0); cell.weight_hh.copy_(ll.rnn.weight_hh_l0)
        cell.bias_ih.copy_(ll.rnn.bias_ih_l0); cell.bias_hh.copy_(ll.rnn.bias_hh_l0)
        h, _ = cell(aggr)
    _check('EdgeLSTM: the LSTM sees a sequence of length 1 (equals one LSTMCell step from a zero state)',
           torch.allclose(o.squeeze(0), h, atol=1e-6), 'messages are summed first, so edge order cannot change the result')
    m = DHierV(nd, ed, H, 3).eval()
    n2s = torch.tensor([0, 0, 1, 1]); perm = torch.tensor([2, 0, 1])
    with torch.no_grad():
        z1 = m(x, ei, ea, n2s); z2 = m(x, ei[:, perm], ea[perm], n2s)
    _check('Full model: permuting the edge order only permutes the flow logits', torch.allclose(z1[perm], z2, atol=1e-5),
           f'max |diff| = {(z1[perm] - z2).abs().max().item():.1e}')

if RUN['S1']:
    safe(unit_tests)
    pd.DataFrame(UNIT).to_csv(os.path.join(OUT_DIR, 'rev2_unit_tests.csv'), index=False)

# %%
# ═══ S2  CORE: NODE KEY × SUBNETAGG, INFERENCE PROBES ═════════════
# V5 = D-Hierarchical exactly as in Tables 4-7 (both node keys there used SubnetAgg); V6 = same without SubnetAgg.
# Probes on V5 (no retraining): 'iso' = every test flow scored alone (no shared nodes or subnets across flows),
# 'unk_iso' = alone and with both endpoints forced to UNK (cold start), 'shuf1/2' = different test batch composition.
if RUN['S2']:
    for seed in SEEDS:
        sp = splits_for(D, seed); tag = f'flow{seed}'
        print(f'\n--- S2 seed {seed}: train={len(sp[0]):,} val={len(sp[1]):,} test={len(sp[2]):,}')
        for key in ('paper', 'ip'):
            safe(run_gnn, 'core', 'V5', key, 'flow', seed, tag, sp, probes=True, order=(seed == SEEDS[0]), ckpt=True)
            safe(run_gnn, 'core', 'V6', key, 'flow', seed, tag, sp, ckpt=True)

# %%
# ═══ S3  HOST IDENTITY AND MEMORISATION ═══════════════════════════
def host_diagnostics():
    ks, kd = make_keys(D, 'ip')
    rows = []
    for ci, c in enumerate(D['classes']):
        m = D['y'] == ci
        vc = pd.Series(D['src'][m]).value_counts()
        rows.append(dict(cls=c, flows=int(m.sum()), src_ips=int(vc.size), dst_ips=int(pd.Series(D['dst'][m]).nunique()),
                         src_nodes_ip_key=int(pd.Series(ks[m]).nunique()), dst_nodes_ip_key=int(pd.Series(kd[m]).nunique()),
                         top_src_ip=vc.index[0], top_src_share=round(float(vc.iloc[0] / m.sum()), 4)))
    return pd.DataFrame(rows)

def group_splits(group_key):
    """Host-disjoint folds: every source endpoint is in exactly one fold, stratified by class as far as the hosts
    allow. Fold k = test, fold k+1 = validation, the rest = training. Flow order inside each set is random."""
    groups = pd.factorize(group_key)[0]
    sgkf = StratifiedGroupKFold(n_splits=GROUP_FOLDS, shuffle=True, random_state=0)
    folds = [te for _, te in sgkf.split(np.zeros(len(D['y'])), D['y'], groups)]
    splits, cov = [], []
    for k in range(GROUP_FOLDS):
        j = (k + 1) % GROUP_FOLDS
        rng = np.random.RandomState(k)
        te, va = rng.permutation(folds[k]), rng.permutation(folds[j])
        tr = rng.permutation(np.concatenate([folds[i] for i in range(GROUP_FOLDS) if i not in (k, j)]))
        splits.append((tr, va, te))
        gtr, gte = set(groups[tr]), set(groups[te])
        for ci, c in enumerate(D['classes']):
            cov.append(dict(dataset=D['name'], fold=k, cls=c, n_train=int((D['y'][tr] == ci).sum()), n_val=int((D['y'][va] == ci).sum()),
                            n_test=int((D['y'][te] == ci).sum()),
                            src_hosts_train=int(len(set(groups[tr][D['y'][tr] == ci]))),
                            src_hosts_test=int(len(set(groups[te][D['y'][te] == ci]))),
                            shared_src_hosts_train_test=len(gtr & gte)))
    return splits, pd.DataFrame(cov)

def temporal_split():
    """Per class, flows ordered by timestamp: first 64% train, next 16% validation, last 20% test."""
    if D['ts'] is None or D['ts_ok'].mean() < 0.95:
        print('temporal split skipped: timestamps missing or unparsable'); return None
    tr, va, te = [], [], []
    for ci in range(nC):
        idx = np.where(D['y'] == ci)[0]
        o = idx[np.lexsort((idx, D['ts'][idx]))]
        n = len(o); a = int(round(0.64 * n)); b = a + int(round(0.16 * n))
        tr.append(o[:a]); va.append(o[a:b]); te.append(o[b:])
    rng = np.random.RandomState(0)
    return tuple(rng.permutation(np.concatenate(z)) for z in (tr, va, te))

if RUN['S3']:
    hd = host_diagnostics(); hd.to_csv(os.path.join(OUT_DIR, 'rev2_host_diagnostics.csv'), index=False)
    print(hd.to_string(index=False))
    gsplits, gcov = group_splits(make_keys(D, 'ip')[0])          # groups = source host as an IP-key node
    gcov.to_csv(os.path.join(OUT_DIR, 'rev2_group_coverage.csv'), index=False)
    print(gcov.pivot_table(index='cls', columns='fold', values=['n_train', 'n_test']).to_string())
    for k in (range(GROUP_FOLDS) if not QUICK else [0, 1]):
        sp = gsplits[k]; tag = f'group{k}'
        print(f'\n--- S3 host-disjoint fold {k}: train={len(sp[0]):,} val={len(sp[1]):,} test={len(sp[2]):,}')
        safe(run_tab, 'identity_group', 'LGBM', 'group', k, tag, sp)
        safe(run_tab, 'identity_group', 'RF', 'group', k, tag, sp)
        safe(run_gnn, 'identity_group', 'V5', 'ip', 'group', k, tag, sp, probes=True)
        safe(run_gnn, 'identity_group', 'V5', 'paper', 'group', k, tag, sp, probes=True)
        safe(run_gnn, 'identity_group', 'V5', 'noip', 'group', k, tag, sp)
    tsp = temporal_split()
    if tsp is not None:
        print(f'\n--- S3 temporal split: train={len(tsp[0]):,} val={len(tsp[1]):,} test={len(tsp[2]):,}')
        for seed in SEEDS[:3]:
            safe(run_tab, 'identity_temporal', 'LGBM', 'temporal', seed, 'temporal', tsp)
            safe(run_gnn, 'identity_temporal', 'V5', 'ip', 'temporal', seed, 'temporal', tsp, probes=True)
            safe(run_gnn, 'identity_temporal', 'V5', 'paper', 'temporal', seed, 'temporal', tsp, probes=True)
    for seed in SEEDS:
        sp = splits_for(D, seed); tag = f'flow{seed}'
        print(f'\n--- S3 flow split {seed}: IPs randomly remapped, IP-free key, shuffled subnets')
        for key in ('ip', 'paper'):
            safe(run_gnn, 'identity_remap', 'V5', key, 'flow', seed, tag, sp, remap=True)
        safe(run_gnn, 'identity_noip', 'V5', 'noip', 'flow', seed, tag, sp)
        safe(run_gnn, 'identity_shufsub', 'V5', 'ip', 'flow', seed, tag, sp, shufsub=True)

# %%
# ═══ S11  RESIDUAL AND LAYERNORM SEPARATELY; TREES WITH IP-KEY NODE FEATURES ═══
# V1 (neither) and V2 (both) are repeated here so that all four cells come from the same run.
for seed in SEEDS:
    sp = splits_for(D, seed); tag = f'flow{seed}'
    print(f'\n--- S11 seed {seed}')
    for key in ('paper', 'ip'):
        for v in ('V2r', 'V2n', 'V1', 'V2'):
            safe(run_gnn, 'resnorm_split', v, key, 'flow', seed, tag, sp)
for seed in SEEDS + SEEDS_EXTRA:
    sp = splits_for(D, seed); tag = f'flow{seed}'
    for m in ('LGBM', 'RF'):
        safe(run_tab, 'tree_ip_nodes', m, 'flow', seed, tag, sp, view='edge+node', node_key='ip')

# %%
# ═══ S4  FULL ABLATION LADDER WITH MATCHED NODE KEYS ══════════════
if RUN['S4']:
    for seed in SEEDS:
        sp = splits_for(D, seed); tag = f'flow{seed}'
        print(f'\n--- S4 seed {seed}')
        for key in ('paper', 'ip'):
            for v in ('V1', 'V2', 'V3', 'V4', 'V7'):
                safe(run_gnn, 'ladder', v, key, 'flow', seed, tag, sp)

# %%
# ═══ S5  BASELINES ON IDENTICAL SPLITS ════════════════════════════
if RUN['S5']:
    for seed in SEEDS:
        sp = splits_for(D, seed); tag = f'flow{seed}'
        print(f'\n--- S5 seed {seed}')
        for m in ('LGBM', 'RF', 'MLP', 'CNN1D', 'LSTM', 'SVM', 'SMOTE+LGBM'):
            safe(run_tab, 'baselines', m, 'flow', seed, tag, sp)
        for key in ('ip', 'paper'):
            safe(run_gnn, 'baselines', 'EGS', key, 'flow', seed, tag, sp)

# %%
# ═══ S6  IMBALANCE HANDLING FOR THE GNN ═══════════════════════════
if RUN['S6']:
    for seed in SEEDS:
        sp = splits_for(D, seed); tag = f'flow{seed}'
        print(f'\n--- S6 seed {seed}')
        for key in ('ip', 'paper'):
            for loss, sampler in (('wce', 'none'), ('focal', 'none'), ('ce', 'sqrt')):
                safe(run_gnn, 'imbalance', 'V5', key, 'flow', seed, tag, sp, loss=loss, sampler=sampler)

# %%
# ═══ S7  FEATURE-SHORTCUT ABLATION ════════════════════════════════
# 'switch' and 'Pairflow' are constant on InSDN (see rev2_record_counts.csv), so they carry no information.
DROPS = [('port_no',), ('packetins', 'psh_ratio'), ('port_no', 'packetins', 'psh_ratio')]
if RUN['S7']:
    for seed in SEEDS:
        sp = splits_for(D, seed); tag = f'flow{seed}'
        print(f'\n--- S7 seed {seed}')
        for drop in DROPS:
            safe(run_tab, 'shortcut', 'LGBM', 'flow', seed, tag, sp, drop=drop)
            for key in ('ip', 'paper'):
                safe(run_gnn, 'shortcut', 'V5', key, 'flow', seed, tag, sp, drop=drop)

# %%
# ═══ S9  CICIDS2017 IDENTITY AND SHORTCUT, CLASS SUPPORT FOR ALL DATASETS ═
# Same flow splits as Tables 5-7 (seeds 0-2). CICIDS2017 uses its original IP_PROTO node key.
def split_support(Dx, seeds):
    rows = []
    for seed in seeds:
        tr, va, te = splits_for(Dx, seed)
        for ci, c in enumerate(Dx['classes']):
            rows.append(dict(dataset=Dx['name'], seed=seed, cls=c, total=int((Dx['y'] == ci).sum()),
                             train=int((Dx['y'][tr] == ci).sum()), val=int((Dx['y'][va] == ci).sum()),
                             test=int((Dx['y'][te] == ci).sum()), rare=bool((Dx['y'] == ci).sum() < RARE_MAX)))
    return rows

def run_cicids(Dc):
    global D, nC
    D_insdn = D
    D, nC = Dc, len(Dc['classes'])
    _CELL.clear(); gc.collect()
    try:
        for seed in (SEEDS[:3] if not QUICK else SEEDS[:1]):
            sp = splits_for(D, seed); tag = f'flow{seed}'
            print(f'\n--- S9 CICIDS2017 flow split {seed}')
            safe(run_tab, 'baselines', 'LGBM', 'flow', seed, tag, sp)
            safe(run_gnn, 'core', 'V5', 'paper', 'flow', seed, tag, sp, probes=True)
            safe(run_tab, 'shortcut', 'LGBM', 'flow', seed, tag, sp, drop=('port',))
            safe(run_gnn, 'shortcut', 'V5', 'paper', 'flow', seed, tag, sp, drop=('port',))
        if not D['has_ip']:
            print('S9: this CICIDS2017 release has no IP columns, so the graph has no host nodes and a host-disjoint '
                  'split is not possible; the port-shortcut and cold-start runs above answer the identity question.')
            return
        hd = host_diagnostics(); hd.to_csv(os.path.join(OUT_DIR, 'rev2_host_diagnostics_cicids.csv'), index=False)
        print(hd.to_string(index=False))
        gsplits, gcov = group_splits(D['src'])               # groups = source IP address
        gcov.to_csv(os.path.join(OUT_DIR, 'rev2_group_coverage_cicids.csv'), index=False)
        for k in (range(GROUP_FOLDS) if not QUICK else [0]):
            sp = gsplits[k]; tag = f'group{k}'
            print(f'\n--- S9 CICIDS2017 host-disjoint fold {k}: train={len(sp[0]):,} val={len(sp[1]):,} test={len(sp[2]):,}')
            safe(run_tab, 'identity_group', 'LGBM', 'group', k, tag, sp)
            safe(run_gnn, 'identity_group', 'V5', 'paper', 'group', k, tag, sp, probes=True)
    finally:
        D, nC = D_insdn, len(D_insdn['classes'])
        _CELL.clear(); gc.collect()

if RUN['S9']:
    SUPPORT = split_support(D, SEEDS)
    Du = safe(load_unsw_labels)
    if Du is not None:
        SUPPORT += split_support(Du, [0, 1, 2]); del Du
    if time_left() > 1800:
        Dc = safe(load_cicids)
        if Dc is not None:
            SUPPORT += split_support(Dc, [0, 1, 2])
            safe(run_cicids, Dc)
            del Dc; gc.collect()
    else:
        print('S9: less than 30 min left, CICIDS2017 runs postponed to the next run')
    pd.DataFrame(SUPPORT).to_csv(os.path.join(OUT_DIR, 'rev2_class_support.csv'), index=False)

# %%
# ═══ S10  FIVE EXTRA SPLITS FOR THE HEADLINE COMPARISONS ══════════
if RUN['S10']:
    for seed in SEEDS_EXTRA:
        sp = splits_for(D, seed); tag = f'flow{seed}'
        print(f'\n--- S10 extra split {seed}')
        for key in ('paper', 'ip'):
            safe(run_gnn, 'core', 'V5', key, 'flow', seed, tag, sp)
            safe(run_gnn, 'core', 'V6', key, 'flow', seed, tag, sp)
        safe(run_tab, 'baselines', 'LGBM', 'flow', seed, tag, sp)
        safe(run_tab, 'baselines', 'RF', 'flow', seed, tag, sp)

# %%
# ═══ S8  SUMMARY, PAIRED STATISTICS, REPRODUCIBILITY, ZIP ═════════
def paired(a, b):
    """b - a over matching seeds: mean, 95% t-interval, paired t-test p, Wilcoxon p."""
    d = np.asarray(b, float) - np.asarray(a, float)
    n = len(d)
    if n < 2:
        return (d.mean() if n else np.nan), np.nan, np.nan, np.nan, np.nan
    se = d.std(ddof=1) / math.sqrt(n)
    h = st.t.ppf(0.975, n - 1) * se if se > 0 else 0.0
    pt = st.ttest_rel(b, a).pvalue if se > 0 else (1.0 if d.mean() == 0 else 0.0)
    try:
        pw = st.wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    except Exception:
        pw = np.nan
    return d.mean(), d.mean() - h, d.mean() + h, pt, pw

DEF = dict(dataset='InSDN', split_type='flow', mode='std', loss='ce', drop='none', shufsub=0, remap=0)
def sel(runs, calib, metric, **f):
    q = runs[runs.calib == calib]
    for k, v in dict(DEF, **f).items():
        q = q[q[k].astype(str) == str(v)]
    return q.groupby('seed')[metric].mean()

def V(v, k, **kw):
    return dict(variant=v, key=k, **kw)

COMPARISONS = []
for k in ('paper', 'ip'):
    COMPARISONS += [(f'SubnetAgg off -> on, {k} key (V6 -> V5)', V('V6', k), V('V5', k)),
                    (f'ResNorm in GCT, {k} key (V1 -> V2)', V('V1', k), V('V2', k)),
                    (f'SubnetAgg alone, {k} key (V1 -> V3)', V('V1', k), V('V3', k)),
                    (f'SubnetAgg after ResNorm, {k} key (V2 -> V4)', V('V2', k), V('V4', k)),
                    (f'ResNorm in EdgeLSTM, {k} key (V4 -> V5)', V('V4', k), V('V5', k)),
                    (f'EdgeLSTM removed, {k} key (V5 -> V7)', V('V5', k), V('V7', k)),
                    (f'Batched -> isolated inference, {k} key', V('V5', k), V('V5', k, mode='iso')),
                    (f'Batched -> cold-start inference, {k} key', V('V5', k), V('V5', k, mode='unk_iso')),
                    (f'Test batch order changed, {k} key', V('V5', k), V('V5', k, mode='shuf1')),
                    (f'LightGBM edge -> D-Hierarchical, {k} key', V('LGBM', 'edge'), V('V5', k)),
                    (f'E-GraphSAGE -> D-Hierarchical, {k} key', V('EGS', k), V('V5', k)),
                    (f'Host-disjoint: LightGBM edge -> D-Hierarchical, {k} key',
                     V('LGBM', 'edge', split_type='group'), V('V5', k, split_type='group')),
                    (f'Host-disjoint: batched -> cold-start, {k} key',
                     V('V5', k, split_type='group'), V('V5', k, split_type='group', mode='unk_iso')),
                    (f'IPs randomly remapped, {k} key', V('V5', k), V('V5', k, remap=1))]
    for loss in ('wce', 'focal', 'ce+sqrt'):
        COMPARISONS.append((f'Loss CE -> {loss}, {k} key', V('V5', k), V('V5', k, loss=loss)))
    for drop in DROPS:
        dn = '+'.join(drop)
        COMPARISONS.append((f'Drop {dn}, D-Hier {k} key', V('V5', k), V('V5', k, drop=dn)))
COMPARISONS += [('Node key IP+Proto+Port -> IP, with SubnetAgg (V5)', V('V5', 'paper'), V('V5', 'ip')),
                ('Node key IP+Proto+Port -> IP, without SubnetAgg (V6)', V('V6', 'paper'), V('V6', 'ip')),
                ('Real /24 subnets -> shuffled subnets, IP key', V('V5', 'ip'), V('V5', 'ip', shufsub=1)),
                ('IP key -> IP-free key', V('V5', 'ip'), V('V5', 'noip')),
                ('Host-disjoint: IP key -> IP-free key', V('V5', 'ip', split_type='group'), V('V5', 'noip', split_type='group')),
                ('LightGBM edge -> RF edge', V('LGBM', 'edge'), V('RF', 'edge'))]
for drop in DROPS:
    dn = '+'.join(drop)
    COMPARISONS.append((f'Drop {dn}, LightGBM edge', V('LGBM', 'edge'), V('LGBM', 'edge', drop=dn)))
CIC = dict(dataset='CICIDS2017')
COMPARISONS += [('CICIDS2017: LightGBM edge -> D-Hierarchical', V('LGBM', 'edge', **CIC), V('V5', 'paper', **CIC)),
                ('CICIDS2017: batched -> isolated inference', V('V5', 'paper', **CIC), V('V5', 'paper', mode='iso', **CIC)),
                ('CICIDS2017: batched -> cold-start inference', V('V5', 'paper', **CIC), V('V5', 'paper', mode='unk_iso', **CIC)),
                ('CICIDS2017: drop port, D-Hierarchical', V('V5', 'paper', **CIC), V('V5', 'paper', drop='port', **CIC)),
                ('CICIDS2017: drop port, LightGBM edge', V('LGBM', 'edge', **CIC), V('LGBM', 'edge', drop='port', **CIC)),
                ('CICIDS2017 host-disjoint: LightGBM edge -> D-Hierarchical',
                 V('LGBM', 'edge', split_type='group', **CIC), V('V5', 'paper', split_type='group', **CIC)),
                ('CICIDS2017 host-disjoint: batched -> cold-start',
                 V('V5', 'paper', split_type='group', **CIC), V('V5', 'paper', split_type='group', mode='unk_iso', **CIC))]

def summarise():
    runs = pd.DataFrame(RUN_ROWS)
    if runs.empty:
        print('no runs'); return None, None
    for c in ('shufsub', 'remap', 'seed'):
        runs[c] = (runs[c] if c in runs else pd.Series(0, index=runs.index)).fillna(0).astype(int)
    keys = ['dataset', 'exp', 'model', 'variant', 'key', 'split_type', 'mode', 'loss', 'drop', 'shufsub', 'remap', 'calib']
    summ = runs.groupby(keys, dropna=False).agg(
        n=('macro_f1', 'size'), macro_f1=('macro_f1', 'mean'), sd=('macro_f1', 'std'),
        macro_f1_ge10=('macro_f1_ge10', 'mean'), sd_ge10=('macro_f1_ge10', 'std'),
        macro_f1_no_rare=('macro_f1_no_rare', 'mean'), sd_no_rare=('macro_f1_no_rare', 'std'),
        macro_f1_covered=('macro_f1_covered', 'mean'), val_macro_f1=('val_macro_f1', 'mean'),
        time_s=('time_s', 'mean')).reset_index()
    summ['ci95'] = [st.t.ppf(0.975, n - 1) * s / math.sqrt(n) if n > 1 else np.nan for n, s in zip(summ.n, summ.sd)]
    summ.to_csv(os.path.join(OUT_DIR, 'rev2_summary.csv'), index=False)
    tests = []
    for name, A, B in COMPARISONS:
        for calib in ('raw', 'cal'):
            for metric in ('macro_f1', 'macro_f1_ge10', 'macro_f1_no_rare'):
                a, b = sel(runs, calib, metric, **A), sel(runs, calib, metric, **B)
                ix = a.index.intersection(b.index)
                if len(ix) == 0:
                    continue
                m, lo, hi, pt, pw = paired(a[ix].values, b[ix].values)
                tests.append(dict(comparison=name, calib=calib, metric=metric, n=len(ix), mean_a=a[ix].mean(),
                                  mean_b=b[ix].mean(), delta=m, ci_lo=lo, ci_hi=hi, p_ttest=pt, p_wilcoxon=pw))
    tests = pd.DataFrame(tests)
    tests.to_csv(os.path.join(OUT_DIR, 'rev2_tests.csv'), index=False)
    show = summ[summ.calib == 'cal'][['dataset', 'exp', 'model', 'split_type', 'loss', 'drop', 'n', 'macro_f1', 'sd',
                                       'macro_f1_ge10', 'macro_f1_no_rare', 'macro_f1_covered']]
    with pd.option_context('display.width', 250, 'display.max_colwidth', 60, 'display.max_rows', 500):
        print('\nSUMMARY (calibrated, mean over seeds/folds)\n'); print(show.round(4).to_string(index=False))
        if len(tests):
            print('\nPAIRED COMPARISONS (calibrated Macro-F1; delta = B - A)\n')
            t = tests[(tests.calib == 'cal') & (tests.metric == 'macro_f1')]
            print(t[['comparison', 'n', 'mean_a', 'mean_b', 'delta', 'ci_lo', 'ci_hi', 'p_ttest', 'p_wilcoxon']]
                  .round(4).to_string(index=False))
    return summ, tests

def repro_record():
    nd, ed = len(D['NF']) * len(D['stats']), len(D['EF'])
    pc = {v: count_params(make_model(v, nd, ed, HIDDEN, nC)) for v in list(VARIANTS) + ['EGS']}
    rec = dict(versions=VERSIONS, gpu=GPU_NAME, seeds=SEEDS, extra_seeds=SEEDS_EXTRA, quick=QUICK,
               rare_classes=f'classes with fewer than {RARE_MAX} flows in total',
               training=dict(hidden=HIDDEN, epochs=EPOCHS, patience=PATIENCE, lr=LR, optimizer='Adam',
                             scheduler=f'CosineAnnealingLR(T_max={EPOCHS}, eta_min={LR / 100})', batch_flows=BATCH,
                             batching='random 512-flow subgraphs; endpoints of the batch flows become the nodes',
                             early_stopping=f'validation Macro-F1, patience {PATIENCE}, best epoch restored'),
               split='flow-stratified 64/16/20 (train_test_split, stratified, random_state = seed)',
               node_dims=dict(node_features=nd, edge_features=ed), param_counts=pc,
               lightgbm=LGB_PARAMS, random_forest=dict(n_estimators=RF_TREES, other='sklearn defaults'),
               calibration=dict(method='per-class additive log-probability offset, coordinate ascent',
                                grid=[-4.0, 4.0, 0.25], rounds=CAL_ROUNDS, fitted_on='validation split only'),
               baselines=dict(MLP='30-256-128-C, dropout 0.2', CNN1D='conv(32,k3)-conv(64,k3)-maxpool-fc',
                              LSTM='features as a length-30 sequence, LSTM(64)', SVM='LinearSVC C=1, softmax of scores',
                              SMOTE='k=min(5, smallest class-1), all classes to majority size, then LightGBM',
                              EGraphSAGE='2 layers, mean of incident edge features, hidden 128, dropout 0.2'),
               imbalance=dict(wce='CE with inverse-sqrt class weights (mean 1)', focal='gamma 2, same alpha',
                              sqrt_sampling='training flows drawn with p ~ 1/sqrt(class count), with replacement'),
               checkpoints='rev2_checkpoints/*.pt (best state_dict of the S2 models)')
    runs = pd.DataFrame(RUN_ROWS)
    if len(runs) and 'n_params' in runs:
        g = runs[(runs.calib == 'raw') & (runs['mode'] == 'std') & runs['n_params'].notna()]
        rec['measured'] = (g.groupby(['variant', 'key'])[['n_params', 'train_s', 's_per_epoch', 'epochs_run',
                                                           'infer_ms_per_1k_flows', 'peak_gpu_mem_mb']]
                           .mean().round(2).reset_index().to_dict('records'))
    with open(os.path.join(OUT_DIR, 'rev2_reproducibility.json'), 'w') as fh:
        json.dump(rec, fh, indent=2, default=str)
    try:
        with open(os.path.join(OUT_DIR, 'rev2_pip_freeze.txt'), 'w') as fh:
            fh.write(subprocess.run([sys.executable, '-m', 'pip', 'freeze'], capture_output=True, text=True).stdout)
    except Exception:
        pass

def make_zip():
    path = os.path.join(OUT_DIR, 'ek_deney_results.zip')
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(glob.glob(os.path.join(OUT_DIR, 'rev2_*'))):
            if os.path.isfile(f):
                z.write(f, os.path.basename(f))
        for f in sorted(glob.glob(os.path.join(CKPT_DIR, '*.pt'))):
            z.write(f, os.path.join('rev2_checkpoints', os.path.basename(f)))
    print('results zip:', path)

if RUN_ROWS:
    _r = pd.DataFrame(RUN_ROWS)
    print(_r.groupby(['exp', 'variant', 'key', 'calib']).macro_f1.agg(['mean', 'std', 'count']).round(3).to_string())
save()
safe(summarise)
safe(repro_record)
safe(make_zip)
print(f'\nTotal runtime: {(time.time() - T_START) / 3600:.2f} h | finished runs: {len(DONE)}')
