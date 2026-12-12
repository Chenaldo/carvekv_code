"""v2 NIAH conditions without modifying the frozen v1 runner."""
from .. import long_context_niah as engine


def main():
    original=engine.condition_configuration
    def mapping(condition,context,**kwargs):
        if condition=='snapkv_mla_smoothed_fixed_60':
            _,target=original('snapkv_mla_adapted_fixed_60',context,**kwargs)
            return 'snapkv_mla_smoothed',target
        if condition=='routed_tail_only_fixed_60':
            _,target=original('tail_only_fixed_60',context,**kwargs)
            return 'routed_tail_only',target
        return original(condition,context,**kwargs)
    parser=engine.build_parser()
    next(a for a in parser._actions if a.dest=='conditions').choices=engine.CONDITIONS+('snapkv_mla_smoothed_fixed_60','routed_tail_only_fixed_60')
    args=parser.parse_args()
    engine.condition_configuration=mapping
    # Source identity records this adapter too, without changing the older key format.
    old_write=engine.write_or_validate_manifest
    from pathlib import Path
    from ..rebuttal_longbench import file_hash
    def write(path,value,**kwargs):
        value['protocol']['v2_adapter_sha']=file_hash(Path(__file__))
        return old_write(path,value,**kwargs)
    engine.write_or_validate_manifest=write
    try:return engine.run(args)
    finally:
        engine.condition_configuration=original
        engine.write_or_validate_manifest=old_write


if __name__=='__main__':raise SystemExit(main())
