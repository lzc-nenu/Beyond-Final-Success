# -*- coding: utf-8 -*-
# 统一层级：任务 j → 事实单元 k → 作答尝试 r（以 manuscript 的设置为准）。
# task/task_key/J 对应任务；item/target_id/fact 对应任务内的评分事实单元。
# fact_id 是提交的证据内容；T_ij 为任务总用时，M_ij 为任务内各事实单元的尝试总量。
"""稀疏长表上的贝叶斯尝试—事实单元—任务联合测量模型。

joint: 原三维模型；success-time: 不估计坚持倾向的二维约简模型。
二者在当前数据中均只能用于明确标注的探索性分析，见实证审计说明。
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from empirical_preprocess import write_csv, write_json


def binary_loglik(logits, outcomes):
    """稳定 Bernoulli 对数似然，保留每条观测的贡献。"""
    logits = np.asarray(logits, dtype=float)
    outcomes = np.asarray(outcomes, dtype=float)
    return outcomes * (-np.logaddexp(0, -logits)) + (1-outcomes) * (-np.logaddexp(0, logits))


def read_csv(path):
    with Path(path).open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def load_data(directory, max_persons=None, seed=20260919, item_level='fact'):
    """只索引实际观测；未接触的任务、事实单元和缺失时长不补零。"""
    directory = Path(directory)
    audit=json.loads((directory/'audit.json').read_text(encoding='utf-8'))
    if audit.get('schema_version')!=2:
        raise ValueError('旧预处理结果按证据标识分题，已废止。请重新 prepare 生成 schema_version=2 数据。')
    rows = [a for a in read_csv(directory / 'attempts.csv') if a['eligible'] == 'True']
    times = [e for e in read_csv(directory / 'episodes.csv') if e['time_eligible'] == 'True']
    persons = sorted({a['person_id'] for a in rows})
    if max_persons is not None:
        if max_persons < 2:
            raise ValueError('max_persons 至少为 2')
        rng = np.random.default_rng(seed)
        persons = sorted(rng.choice(persons, min(max_persons, len(persons)), replace=False).tolist())
    people = set(persons)
    rows = [a for a in rows if a['person_id'] in people]
    times = [e for e in times if e['person_id'] in people]
    if not rows:
        raise ValueError('无可估计的尝试记录')
    tasks = sorted({a['task_key'] for a in rows})
    times = [e for e in times if e['task_key'] in tasks]
    if item_level not in {'fact', 'task'}:
        raise ValueError('item_level 必须为 fact 或 task')
    if any(not a.get('target_id') for a in rows):
        raise ValueError('入选记录必须具有经规则重建的 target_id')
    item_key = lambda a: (a['task_key'], a['target_id'] if item_level == 'fact' else '*pooled*')
    items = sorted({item_key(a) for a in rows})
    pi, ti, fi = ({v: i for i, v in enumerate(x)} for x in (persons, tasks, items))
    cont = [i for i, a in enumerate(rows) if a['d'] != '']
    data = dict(N=len(persons), J=len(tasks), F=len(items),
        person=np.array([pi[a['person_id']] for a in rows], dtype=np.int32),
        task=np.array([ti[a['task_key']] for a in rows], dtype=np.int32),
        item=np.array([fi[item_key(a)] for a in rows], dtype=np.int32),
        r0=np.array([int(a['r'])-1 for a in rows], dtype=float),
        y=np.array([int(a['y']) for a in rows], dtype=np.int32),
        cont_rows=np.array(cont, dtype=np.int32),
        d=np.array([int(rows[i]['d']) for i in cont], dtype=np.int32),
        time_person=np.array([pi[e['person_id']] for e in times], dtype=np.int32),
        time_task=np.array([ti[e['task_key']] for e in times], dtype=np.int32),
        logT=np.log(np.array([float(e['T_seconds']) for e in times])),
        logM=np.log1p(np.array([int(e['M']) for e in times], dtype=float)))
    if not set(data['y']).issubset({0,1}) or not set(data['d']).issubset({0,1}):
        raise ValueError('Y 和 D 必须采用 0/1 编码')
    if np.any(data['y'][data['cont_rows']] != 0):
        raise ValueError('继续决策只能对应失败尝试')
    if any(not np.isfinite(data[k]).all() for k in ('r0','logT','logM')) or np.any(data['r0'] < 0):
        raise ValueError('尝试序号或作答时长不合法')
    return data, dict(persons=persons, tasks=tasks, items=items)


def identification_errors(data, model):
    errors = []
    if len(np.unique(data['y'])) < 2:
        errors.append('接受结果没有 0/1 变异')
    if model == 'joint' and len(np.unique(data['d'])) < 2:
        errors.append('继续决策没有 0/1 变异，无法充分识别坚持倾向')
    if data['N'] < 2 or data['J'] < 2:
        errors.append('需要至少两名参与者和两个任务；这只是最低检查，不保证经验识别')
    if len(data['logT']) < 2 or np.ptp(data['logT']) == 0:
        errors.append('有效作答时长不足或没有变异')
    return errors


def joint_model(data, model='joint'):
    """采用论文主体先验，固定潜在均值为 0、方差为 1。

    对观测到的已启动历史条件建模；无启动子模型，S/Q 无额外似然。
    item_level=task 时 a/b/alpha 为任务内共享参数，属于显式约简模型。
    """
    import jax.numpy as jnp
    import numpyro
    import numpyro.distributions as dist

    N, J, F = data['N'], data['J'], data['F']
    dim = 3 if model == 'joint' else 2
    L = numpyro.sample('L_Omega', dist.LKJCholesky(dim, concentration=2.0))
    z = numpyro.sample('z', dist.Normal(0,1).expand((N,dim)).to_event(2))
    eta = numpyro.deterministic('eta', z @ L.T)
    numpyro.deterministic('Omega', L @ L.T)
    b = numpyro.sample('b', dist.Normal(0,1.5).expand((F,)).to_event(1))
    a = numpyro.sample('a', dist.LogNormal(0,0.5).expand((F,)).to_event(1))
    delta = numpyro.sample('delta', dist.Normal(0,0.5).expand((J,)).to_event(1))
    beta = numpyro.sample('beta', dist.Normal(0,2).expand((J,)).to_event(1))
    chi = numpyro.sample('chi', dist.HalfNormal(1))
    sigma = numpyro.sample('sigma_T', dist.HalfNormal(1))
    person, task, item = (jnp.asarray(data[k]) for k in ('person','task','item'))
    r0 = jnp.asarray(data['r0'])
    logits = a[item] * (eta[person,0] - b[item]) + delta[task] * r0
    numpyro.sample('success', dist.Bernoulli(logits=logits).to_event(1), obs=jnp.asarray(data['y']))
    if model == 'joint':
        alpha = numpyro.sample('alpha', dist.Normal(0,2).expand((F,)).to_event(1))
        loading = numpyro.sample('lambda', dist.LogNormal(0,0.5).expand((J,)).to_event(1))
        zeta = numpyro.sample('zeta', dist.Normal(0,0.5).expand((J,)).to_event(1))
        index = jnp.asarray(data['cont_rows'])
        clogits = alpha[item[index]] + loading[task[index]] * eta[person[index],2] + zeta[task[index]] * r0[index]
        numpyro.sample('continuation', dist.Bernoulli(logits=clogits).to_event(1), obs=jnp.asarray(data['d']))
    mu = beta[jnp.asarray(data['time_task'])] + chi * jnp.asarray(data['logM']) - eta[jnp.asarray(data['time_person']),1]
    numpyro.sample('log_duration', dist.Normal(mu, sigma).to_event(1), obs=jnp.asarray(data['logT']))


def finite_number(value):
    value = float(value)
    return value if np.isfinite(value) else None


def diagnostic_value(key, value):
    value = finite_number(value)
    # 极短链的自相关估计可能给出非正 ESS；不能作为有效诊断数值报告。
    return None if key in {'n_eff','r_hat'} and value is not None and value <= 0 else value


def parameter_summaries(samples, mapping):
    from numpyro.diagnostics import summary
    # Cholesky 因子固定零元素、相关矩阵对角线和辅助变量 z 不作实质性诊断。
    selected = {k:v for k,v in samples.items() if k not in {'L_Omega','Omega','z'}}
    statistics = summary(selected, prob=0.95, group_by_chain=True)
    rows = []
    for name, stat in statistics.items():
        for idx in np.ndindex(stat['mean'].shape):
            row = dict(parameter=name, index=','.join(map(str,idx)))
            if name == 'eta':
                row.update(person_id=mapping['persons'][idx[0]],
                           trait=['theta_A','nu_A','kappa_E'][idx[1]])
            elif name in {'a','b','alpha'}:
                row.update(task_key=mapping['items'][idx[0]][0], target_id=mapping['items'][idx[0]][1])
            elif name in {'beta','delta','lambda','zeta'}:
                row['task_key'] = mapping['tasks'][idx[0]]
            for key, val in stat.items():
                row[key] = diagnostic_value(key, np.asarray(val)[idx])
            rows.append(row)
    omega = np.asarray(samples['Omega'])
    for a in range(omega.shape[-1]):
        for b in range(a+1, omega.shape[-1]):
            stat = summary({'rho': omega[:,:,a,b]}, prob=.95)['rho']
            rows.append(dict(parameter='rho', index=f'{a},{b}',
                             **{k:diagnostic_value(k,v) for k,v in stat.items()}))
    return rows


def conditional_ppc(samples, data, mapping, n_draws, seed):
    """固定已观测风险集的条件后验预测检验，不冒充完整历史复制。"""
    from scipy.special import expit
    rng = np.random.default_rng(seed)
    flat = {k:np.asarray(v).reshape((-1,)+v.shape[2:]) for k,v in samples.items()}
    select = rng.choice(len(flat['chi']), min(n_draws,len(flat['chi'])), replace=False)
    predictions = {key:[] for key in ('success','log_duration')}
    if 'alpha' in flat:
        predictions['continuation'] = []
    for index in select:
        p = {k:v[index] for k,v in flat.items()}
        logits = p['a'][data['item']] * (p['eta'][data['person'],0]-p['b'][data['item']]) + p['delta'][data['task']] * data['r0']
        predictions['success'].append(rng.binomial(1,expit(logits)))
        mu = p['beta'][data['time_task']] + p['chi']*data['logM'] - p['eta'][data['time_person'],1]
        predictions['log_duration'].append(rng.normal(mu,p['sigma_T']))
        if 'alpha' in p:
            q = data['cont_rows']
            logits = p['alpha'][data['item'][q]] + p['lambda'][data['task'][q]] * p['eta'][data['person'][q],2] + p['zeta'][data['task'][q]]*data['r0'][q]
            predictions['continuation'].append(rng.binomial(1,expit(logits)))
    observed = dict(success=data['y'], log_duration=data['logT'], continuation=data['d'])
    tasks = dict(success=data['task'], log_duration=data['time_task'], continuation=data['task'][data['cont_rows']])
    result = []
    for name, predicted in predictions.items():
        matrix = np.array(predicted)
        for task in [-1]+list(range(data['J'])):
            mask = np.ones(len(observed[name]),dtype=bool) if task < 0 else tasks[name] == task
            if not mask.any():
                continue
            statistics = [('mean',np.mean)]
            if name == 'log_duration' and mask.sum() > 1:
                statistics += [('sd',np.std)]
            for statistic, function in statistics:
                rep = function(matrix[:,mask], axis=1)
                obs = function(observed[name][mask])
                result.append(dict(component=name, statistic=statistic,
                    task_key='ALL' if task<0 else mapping['tasks'][task],
                    n=int(mask.sum()), observed=float(obs), predictive_mean=float(rep.mean()),
                    predictive_lower=float(np.quantile(rep,.025)), predictive_upper=float(np.quantile(rep,.975)),
                    posterior_predictive_p=float(np.mean(rep>=obs)), check_type='conditional_on_observed_risk_sets'))
    return result


def fit(directory, output, model='joint', exploratory=False, item_level='fact',
        warmup=1000, samples=1000, chains=2, target_accept=0.95,
        max_tree_depth=10, seed=20260919, max_persons=None, ppc_draws=200):
    directory, output = Path(directory), Path(output)
    if not exploratory:
        raise ValueError('已按任务规则重建目标，但发布版本对应、缺失机制和当前施测内停止的解释仍需评估。'
                         '请先阅读 audit.md；探索性实证分析使用 --exploratory。')
    if model not in {'joint','success-time'}:
        raise ValueError('未知模型')
    if warmup < 1 or samples < 4 or chains < 1 or not .5 < target_accept < 1 or max_tree_depth < 1 or ppc_draws < 1:
        raise ValueError('MCMC/PPC 参数不合法：samples>=4，其他计数为正，0.5<target_accept<1')
    data, mapping = load_data(directory, max_persons, seed, item_level)
    errors = identification_errors(data, model)
    if errors:
        raise ValueError('拟合前检查未通过：' + '；'.join(errors))
    if output.exists() and any(output.iterdir()):
        raise ValueError(f'输出目录非空，请使用新目录：{output}')
    try:
        import jax
        import numpyro
        from numpyro.infer import MCMC, NUTS
        from numpyro.infer.initialization import init_to_median
    except ImportError as exc:
        raise RuntimeError('请先安装 requirements_empirical.txt 中的依赖') from exc
    jax.config.update('jax_enable_x64', True)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output/'index_mapping.json', mapping)
    audit = json.loads((directory/'audit.json').read_text(encoding='utf-8'))
    warnings = list(audit['assumptions'])
    if model == 'success-time':
        warnings.append('约简模型不估计坚持倾向；条件于已观测历史，不能用于原三维模型的结构解释。')
    if item_level == 'task':
        warnings.append('a/b/alpha 在任务内共享，改变了原事实单元参数化；任务内证据选择仍可能导致混合与局部相依。')
    item_variation = sum(len(np.unique(data['y'][data['item']==i])) == 2 for i in range(data['F']))
    warnings.append(f'{data["F"]-item_variation}/{data["F"]} 个估计单元的接受结果无变异，其参数可能主要由先验约束。')
    person_tasks = [len(np.unique(data['task'][data['person']==i])) for i in range(data['N'])]
    warnings.append(f'{sum(n<2 for n in person_tasks)}/{data["N"]} 名参与者仅有一个任务，潜在特质区分信息有限。')
    config = dict(model=model, exploratory=True, item_level=item_level,
        warmup=warmup, samples=samples, chains=chains, target_accept=target_accept,
        max_tree_depth=max_tree_depth, seed=seed, max_persons=max_persons, ppc_draws=ppc_draws,
        N=data['N'], J=data['J'], F=data['F'], n_attempts=len(data['y']),
        n_decisions=len(data['d']), n_times=len(data['logT']),
        source_sha256=audit['sha256'],rules_sha256=audit['rules_sha256'],
        source_commit=audit['source_commit'],preprocessing=audit['settings'], warnings=warnings,
        versions=dict(numpy=np.__version__, jax=jax.__version__, numpyro=numpyro.__version__),
        prior='manuscript_main: b_sd=1.5, log_a_sd=.5, delta_sd=.5, alpha_sd=2, log_lambda_sd=.5, zeta_sd=.5, beta_sd=2, LKJ=2')
    write_json(output/'run_config.json', config)
    kernel = NUTS(joint_model, target_accept_prob=target_accept, max_tree_depth=max_tree_depth,
                  init_strategy=init_to_median(num_samples=20))
    sampler = MCMC(kernel, num_warmup=warmup, num_samples=samples, num_chains=chains,
                   chain_method='sequential', progress_bar=True)
    sampler.run(jax.random.PRNGKey(seed), data, model,
                extra_fields=('diverging','num_steps','accept_prob','potential_energy'))
    posterior = {k:np.asarray(v) for k,v in sampler.get_samples(group_by_chain=True).items()}
    np.savez_compressed(output/'posterior_samples.npz', **posterior)
    rows = parameter_summaries(posterior, mapping)
    write_csv(output/'parameter_summary.csv', rows)
    write_csv(output/'person_scores.csv', [r for r in rows if r['parameter']=='eta'])
    write_csv(output/'conditional_ppc.csv', conditional_ppc(posterior, data, mapping, ppc_draws, seed+1))
    extra = {k:np.asarray(v) for k,v in sampler.get_extra_fields(group_by_chain=True).items()}
    np.savez_compressed(output/'sampler_diagnostics.npz', **extra)
    rhats = [r['r_hat'] for r in rows if r['r_hat'] is not None]
    ess = [r['n_eff'] for r in rows if r['n_eff'] is not None]
    missing_diagnostics = sum(r['r_hat'] is None or r['n_eff'] is None for r in rows)
    diagnostics = dict(max_rhat=max(rhats, default=None), min_ess=min(ess, default=None),
        n_unavailable_diagnostics=missing_diagnostics,
        divergences=int(extra['diverging'].sum()),
        tree_depth_saturations=int((extra['num_steps'] >= 2**max_tree_depth-1).sum()),
        mean_accept_prob=float(extra['accept_prob'].mean()), chains=chains,
        scope='computation_only_not_measurement_validity')
    diagnostics['convergence_pass'] = bool(chains>=2 and missing_diagnostics==0 and rhats and ess and
        max(rhats)<1.01 and min(ess)>=100 and diagnostics['divergences']==0 and diagnostics['tree_depth_saturations']==0)
    write_json(output/'diagnostics.json', diagnostics)
    write_json(output/'fit_status.json', dict(completed=True, convergence_pass=diagnostics['convergence_pass'],
        interpretation='exploratory_only', message='采样完成不代表收敛或测量效度成立。'))
    return diagnostics
