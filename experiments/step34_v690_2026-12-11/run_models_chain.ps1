# v6.9.0 README numbers: every arm strictly one after another, in one process (no overlapping chains).
Set-Location D:\Research\moe-ssd-cpu\experiments\step34_v690_2026-12-11
Remove-Item models_chain.done -ErrorAction SilentlyContinue
$env:MB_OUT = 'models_v690.jsonl'
$m = 'M_ssd@short,M_ram@short,M_max@short,M_lite@short,M_prompt@short,M_gen@short,' +
     'M_ssd@32,M_ram@32,M_max@32,M_lite@32,M_prompt@32,M_gen@32,M_max@128,M_ram@128,M_ssd@128'
$q = 'Q_ssd@short,Q_ram@short,Q_max@short,Q_lite@short,Q_prompt@short,Q_gen@short,' +
     'Q_ssd@32,Q_ram@32,Q_max@32,Q_lite@32,Q_prompt@32,Q_gen@32,Q_max@128,Q_ram@128,Q_ssd@128'
python models_bench.py $m *> models_chain_m_console.log
python models_bench.py $q *> models_chain_q_console.log
"done" | Set-Content models_chain.done
