"""v2 conditions over the validated v1 quality engine; no alternate attention implementation."""
from pathlib import Path
from .. import rebuttal_longbench as engine
from .conditions import OPTIONS, configure


class Initialized(Exception):pass


def main():
    parser=engine.build_parser()
    run_parser=next(a for a in parser._actions if a.dest=='command').choices['run']
    next(a for a in run_parser._actions if a.dest=='methods').choices=tuple(engine.METHODS)+tuple(OPTIONS)
    run_parser.add_argument('--init-only',action='store_true',help='write run identity without loading weights, before strict import')
    args=parser.parse_args()
    old_configure,old_check,old_load=engine.configure_method,engine.check_identity,engine.load_local_model
    def check(path,identity):
        identity={**identity,'v2_extension_sha':{n:engine.file_hash(Path(__file__).with_name(n))
                                               for n in ('run_quality.py','conditions.py')}}
        return old_check(path,identity)
    def no_load(*a,**kw):raise Initialized()
    try:
        engine.configure_method=configure
        engine.check_identity=check
        if getattr(args,'init_only',False):engine.load_local_model=no_load
        try:return args.func(args)
        except Initialized:return 0
    finally:
        engine.configure_method,engine.check_identity,engine.load_local_model=old_configure,old_check,old_load


if __name__=='__main__':raise SystemExit(main())
