#!/usr/bin/env python3
"""lit_store.py: a local folder that stands in for the S3 bucket of the original runs.

The original jobs read their inputs from, and wrote their outputs to, a private cloud bucket with `aws s3 ...`.
In this release the jobs call `lit_s3 ...` instead (defined in lit_env.sh), which runs this script, and name
store locations as `$LIT_STORE/<key>`. An `s3://<bucket>/<key>` argument is also accepted and mapped to the local
file `$LIT_STORE/<key>`, so the layout of $LIT_STORE follows the keys in the README's Inputs table (for example
`$LIT_STORE/lomba/es/enspa_dev.tar.gz`). Paths inside $LIT_STORE behave exactly like s3:// keys (syncing from a
missing prefix copies nothing; rm is allowed); other local paths behave like local paths in `aws s3`.

Supported, with the same meaning as `aws s3`: cp, sync, ls, rm, presign (returns a file:// URL), the
--recursive, --exclude and --include options, and `-` for stdin/stdout in cp. Options that only matter for a
cloud bucket (--profile, --region, --endpoint-url, --only-show-errors, ...) are accepted and ignored.
Nothing here touches the network or anything outside $LIT_STORE and the paths given on the command line.
"""
import datetime
import fnmatch
import os
import shutil
import sys

IGNORED_FLAGS = {'--only-show-errors', '--quiet', '--no-progress', '--size-only', '--exact-timestamps',
                 '--no-follow-symlinks', '--human-readable', '--summarize', '--delete'}
IGNORED_WITH_VALUE = {'--profile', '--region', '--endpoint-url', '--expires-in', '--output', '--storage-class'}


def die(msg, code=1):
    print(f'lit_s3: {msg}', file=sys.stderr)
    sys.exit(code)


def store_root():
    root = os.environ.get('LIT_STORE')
    if not root or not os.path.isdir(root):
        die('LIT_STORE is not set or is not a folder (see the README, "Running the training code").', 2)
    return os.path.abspath(root)


def is_s3(p):
    """True for s3:// keys and for paths inside $LIT_STORE (both name a location in the store)."""
    if p.startswith('s3://'):
        return True
    root = os.environ.get('LIT_STORE')
    if not root or not os.path.isdir(root) or p == '-':
        return False
    root, full = os.path.realpath(root), os.path.realpath(p)
    return full == root or full.startswith(root + os.sep)


def local_path(p):
    """s3://bucket/key -> $LIT_STORE/key; local paths (including $LIT_STORE/key) are returned unchanged."""
    if not p.startswith('s3://'):
        return p
    rest = p[len('s3://'):]
    key = rest.split('/', 1)[1] if '/' in rest else ''
    full = os.path.normpath(os.path.join(store_root(), key))
    root = store_root()
    if full != root and not full.startswith(root + os.sep):
        die(f'key escapes LIT_STORE: {p}')
    if p.endswith('/') and not full.endswith('/'):
        full += '/'
    return full


def parse(argv):
    pos, flt, rec, delete = [], [], False, False
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in ('--exclude', '--include'):
            if i + 1 >= len(argv):
                die(f'{a} needs a pattern')
            flt.append((a[2:], argv[i + 1].strip('"\'')))
            i += 2
            continue
        if a == '--recursive':
            rec = True
        elif a == '--delete':
            delete = True
        elif a in IGNORED_FLAGS:
            pass
        elif a in IGNORED_WITH_VALUE:
            i += 1
        elif a.startswith('--') and '=' in a and a.split('=', 1)[0] in IGNORED_WITH_VALUE:
            pass
        elif a.startswith('--'):
            die(f'unsupported option {a}')
        else:
            pos.append(a)
        i += 1
    return pos, flt, rec, delete


def included(rel, flt):
    """aws s3 filter rules: everything is included, then each filter in order may change that; the last match wins."""
    ok = True
    for kind, pat in flt:
        if fnmatch.fnmatchcase(rel, pat):
            ok = kind == 'include'
    return ok


def copy_file(src, dst):
    os.makedirs(os.path.dirname(os.path.abspath(dst)) or '.', exist_ok=True)
    tmp = f'{dst}.lit_tmp{os.getpid()}'
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def walk(base):
    for d, _, files in os.walk(base):
        for f in files:
            if '.lit_tmp' in f:
                continue
            full = os.path.join(d, f)
            yield os.path.relpath(full, base), full


def cmd_cp(argv):
    pos, flt, rec, _ = parse(argv)
    if len(pos) != 2:
        die('cp needs SOURCE and DESTINATION')
    s_raw, d_raw = pos
    if s_raw == '-':
        dst = local_path(d_raw)
        os.makedirs(os.path.dirname(dst) or '.', exist_ok=True)
        with open(dst, 'wb') as f:
            shutil.copyfileobj(sys.stdin.buffer, f)
        return 0
    src = local_path(s_raw)
    if d_raw == '-':
        if not os.path.isfile(src):
            die(f'not found: {s_raw}')
        with open(src, 'rb') as f:
            shutil.copyfileobj(f, sys.stdout.buffer)
        return 0
    dst = local_path(d_raw)
    if rec:
        if not os.path.isdir(src):
            die(f'not found: {s_raw}')
        for rel, full in walk(src):
            if included(rel, flt):
                copy_file(full, os.path.join(dst, rel))
        return 0
    if not os.path.isfile(src):
        die(f'not found: {s_raw}')
    if d_raw.endswith('/') or os.path.isdir(dst):
        dst = os.path.join(dst, os.path.basename(src))
    copy_file(src, dst)
    return 0


def cmd_sync(argv):
    pos, flt, _, delete = parse(argv)
    if len(pos) != 2:
        die('sync needs SOURCE and DESTINATION')
    src, dst = local_path(pos[0]), local_path(pos[1])
    if not os.path.isdir(src):
        if is_s3(pos[0]):
            return 0          # like aws: syncing from an empty prefix copies nothing
        die(f'source folder does not exist: {pos[0]}')
    seen = set()
    for rel, full in walk(src):
        if not included(rel, flt):
            continue
        seen.add(rel)
        out = os.path.join(dst, rel)
        st = os.stat(full)
        if os.path.isfile(out):
            so = os.stat(out)
            if so.st_size == st.st_size and so.st_mtime >= st.st_mtime:
                continue
        copy_file(full, out)
    if delete and os.path.isdir(dst):
        for rel, full in list(walk(dst)):
            if rel not in seen and included(rel, flt):
                os.remove(full)
    return 0


def ls_line(full, name):
    st = os.stat(full)
    t = datetime.datetime.fromtimestamp(st.st_mtime).strftime('%Y-%m-%d %H:%M:%S')
    return f'{t} {st.st_size:>10} {name}'


def cmd_ls(argv):
    pos, _, rec, _ = parse(argv)
    if len(pos) != 1:
        die('ls needs one s3:// path')
    p = local_path(pos[0])
    root = store_root()
    if rec:
        base = p.rstrip('/')
        found = False
        cands = [base] if os.path.isfile(base) else []
        parent, stem = (base, '') if os.path.isdir(base) and pos[0].endswith('/') else os.path.split(base)
        if os.path.isdir(parent):
            for rel, full in walk(parent):
                if rel.startswith(stem) and full not in cands:
                    cands.append(full)
        for full in sorted(cands):
            print(ls_line(full, os.path.relpath(full, root)))
            found = True
        return 0 if found else 1
    if pos[0].endswith('/'):
        parent, stem = p.rstrip('/'), ''
    else:
        parent, stem = os.path.split(p)
    if not os.path.isdir(parent):
        return 1
    found = False
    for name in sorted(os.listdir(parent)):
        if not name.startswith(stem) or '.lit_tmp' in name:
            continue
        full = os.path.join(parent, name)
        if os.path.isdir(full):
            print(f'{"PRE":>30} {name}/')
        else:
            print(ls_line(full, name))
        found = True
    return 0 if found else 1


def cmd_rm(argv):
    pos, flt, rec, _ = parse(argv)
    if len(pos) != 1 or not is_s3(pos[0]):
        die('rm needs one path inside LIT_STORE (or s3:// key)')
    p = local_path(pos[0])
    if rec:
        if os.path.isdir(p):
            for rel, full in list(walk(p)):
                if included(rel, flt):
                    os.remove(full)
        return 0
    if not os.path.isfile(p):
        die(f'not found: {pos[0]}')
    os.remove(p)
    return 0


def cmd_presign(argv):
    pos, _, _, _ = parse(argv)
    if len(pos) != 1:
        die('presign needs one s3:// path')
    print('file://' + os.path.abspath(local_path(pos[0])))
    return 0


def main():
    if len(sys.argv) < 2:
        die('usage: lit_s3 {cp|sync|ls|rm|presign} ...')
    cmd = {'cp': cmd_cp, 'sync': cmd_sync, 'ls': cmd_ls, 'rm': cmd_rm, 'presign': cmd_presign}.get(sys.argv[1])
    if cmd is None:
        die(f'unsupported command {sys.argv[1]}')
    try:
        sys.exit(cmd(sys.argv[2:]))
    except BrokenPipeError:
        sys.exit(0)


if __name__ == '__main__':
    main()
