"""Print commands by default; --execute runs one named task, never all jobs in parallel."""
import argparse,shlex,subprocess,sys


def commands(root='results/rebuttal_v2'):
    run=[sys.executable,'-m','experiments.decision_grade.rebuttal_v2.run_quality']
    inputs=root+'/inputs48/samples.json';small=root+'/inputs96/samples.json'
    anchors=['full_cache','effective_support_routed','routed_tail_only','snapkv_mla_adapted']
    ablations=['routed_global_only','routed_fixed_quota','routed_rank_mean','routed_single_l16','routed_no_pooling']
    baselines=['snapkv_mla_smoothed','h2o_mla_adapted']
    def quality(name,methods,samples=inputs,ratio='.60'):
        return run+['run','--model-path','.','--device','cuda:0','--device-map','two_gpu','--split-layer','14',
                    '--samples-json',samples,'--output-dir',root+'/'+name,'--retained-ratio',ratio,'--methods']+methods
    tasks={}
    tasks['cohort48']=[sys.executable,'-m','experiments.decision_grade.rebuttal_v2.cohorts',
                       '--base-samples','results/rebuttal_4090/inputs8k/samples.json','--output-dir',root+'/inputs48']
    tasks['subset96']=[sys.executable,'-m','experiments.decision_grade.rebuttal_v2.cohorts',
                      '--base-samples',inputs,'--subset','--samples-per-task','12','--output-dir',root+'/inputs96']
    tasks['core']=quality('core48',anchors+ablations+baselines)
    tasks['init-core']=tasks['core']+['--init-only']
    tasks['import-anchors']=[sys.executable,'-m','experiments.decision_grade.rebuttal_v2.import_records',
                           '--source-dir','results/rebuttal_4090/anchors8k',
                           '--old-samples','results/rebuttal_4090/inputs8k/samples.json',
                           '--new-samples',inputs,'--destination',root+'/core48']
    tasks['analyze-core']=run+['analyze','--samples-json',inputs,'--run-dirs',root+'/core48','--output-dir',root+'/analysis_core']
    tasks['mechanisms']=quality('mechanisms96',['effective_support_routed','routed_rank_mean','v2_raw_mean','v2_no_value','v2_content_only'],small)
    tasks['sensitivity']=quality('sensitivity96',['effective_support_routed','v2_qg128','v2_qg256','v2_qt128','v2_qt256',
                                                'v2_committee3','v2_committee_alt','v2_pool2','v2_pool8'],small)
    for group in ('mechanisms','sensitivity'):
        tasks['analyze-'+group]=run+['analyze','--samples-json',small,'--run-dirs',root+'/'+group+'96','--output-dir',root+'/analysis_'+group]
    for ratio in (40,50,70,80):tasks['curve'+str(ratio)]=quality('curve'+str(ratio),['effective_support_routed','snapkv_mla_smoothed'],ratio=str(ratio/100))
    tasks['curve80-routing']=quality('routing80',['effective_support_routed','routed_tail_only','routed_fixed_quota'],small,'.80')
    for task,directory,source in [('mechanisms','mechanisms96','core48'),('sensitivity','sensitivity96','core48'),
                                   ('curve80-routing','routing80','curve80')]:
        tasks['init-'+task]=tasks[task]+['--init-only']
        tasks['import-'+task]=[sys.executable,'-m','experiments.decision_grade.rebuttal_v2.import_records',
                               '--source-dir',root+'/'+source,'--old-samples',inputs,
                               '--new-samples',small,'--destination',root+'/'+directory]
    tasks['analyze-curve']=[sys.executable,'-m','experiments.decision_grade.rebuttal_v2.analyze_curve','--samples-json',inputs,
                          '--run-dirs',root+'/core48']+[root+'/curve'+str(r) for r in (40,50,70,80)]+['--output-dir',root+'/analysis_curve']
    prepare=run+['prepare','--model-path','.','--longbench-archive','LongBench_data.zip']
    tasks['prepare-natural16']=prepare+['--tasks','gov_report','qmsum','--contexts','16384','--min-input-tokens','16384',
                                      '--samples-per-task','24','--output-dir',root+'/natural16']
    tasks['prepare-code-long']=prepare+['--tasks','repobench-p','--contexts','16384','32768','--min-input-tokens','32768',
                                      '--samples-per-task','20','--output-dir',root+'/code_long']
    for group in ('natural16','code_long'):
        tasks[group]=quality('quality_'+group,['full_cache','effective_support_routed','snapkv_mla_smoothed','h2o_mla_adapted'],root+'/'+group+'/samples.json')
        tasks['analyze-'+group]=run+['analyze','--samples-json',root+'/'+group+'/samples.json',
                                    '--run-dirs',root+'/quality_'+group,'--output-dir',root+'/analysis_'+group]
    tasks['niah']=[sys.executable,'-m','experiments.decision_grade.rebuttal_v2.niah',
                   '--model-path','.','--device','cuda:0','--device-map','two_gpu','--split-layer','14',
                   '--contexts','16384','32768','--trials-per-depth','20','--conditions',
                   'full_cache','carvekv_fixed_60','routed_tail_only_fixed_60','snapkv_mla_smoothed_fixed_60',
                   '--output-dir',root+'/niah']
    tasks['prepare-budget']=[sys.executable,'-m','experiments.decision_grade.rebuttal_v2.budget','prepare',
                            '--model-path','.','--output-dir',root+'/budget_inputs']
    tasks['budget']=[sys.executable,'-m','experiments.decision_grade.rebuttal_v2.budget','run',
                    '--model-path','.','--windows-json',root+'/budget_inputs/windows.json','--output-dir',root+'/budget']
    return tasks


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('task',choices=commands())
    p.add_argument('--execute',action='store_true');p.add_argument('--output-root',default='results/rebuttal_v2')
    a=p.parse_args();cmd=commands(a.output_root)[a.task];print(shlex.join(cmd),flush=True)
    if a.execute:raise SystemExit(subprocess.call(cmd))
