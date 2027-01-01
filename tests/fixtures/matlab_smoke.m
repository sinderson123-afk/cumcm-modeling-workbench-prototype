%% MATLAB runtime smoke test for Agent3
clear; clc; close all;
rng(42, 'twister');
tic;

% Two-source, two-destination transportation LP.
cost = [2; 3; 4; 1];
supply = [500; 300];
demand = [200; 150];
A = [1 1 0 0; 0 0 1 1];
b = supply;
Aeq = [1 0 1 0; 0 1 0 1];
beq = demand;
lb = zeros(4, 1);
options = optimoptions('linprog', 'Display', 'none');
[x, fval, exitflag] = linprog(cost, A, b, Aeq, beq, lb, [], options);
assert(exitflag > 0, 'SmokeTest:NoConvergence', 'linprog did not converge.');

objective_cost = fval;
route_11 = x(1);
route_12 = x(2);
route_21 = x(3);
route_22 = x(4);
demand_fulfillment = sum(x) / sum(demand);
input_total_supply = sum(supply);
algo_names = {'linprog'};

metric_names = {'objective_cost', 'route_11', 'route_12', 'route_21', ...
                'route_22', 'demand_fulfillment', 'input_total_supply'};
metric_roles = {'objective', 'decision_var', 'decision_var', 'decision_var', ...
                'decision_var', 'derived_kpi', 'input_param'};
metric_symbols = {'Z^*', 'x_{11}', 'x_{12}', 'x_{21}', 'x_{22}', '\eta', 'S'};
metric_meanings = {'最小运输成本', '仓库1至需求点1运量', '仓库1至需求点2运量', ...
                   '仓库2至需求点1运量', '仓库2至需求点2运量', ...
                   '需求满足率', '总供应量'};
metric_units = {'元', '吨', '吨', '吨', '吨', '', '吨'};
metric_kinds = {'currency', 'real', 'real', 'real', 'real', 'rate', 'real'};
results_meta = struct('name', metric_names, 'role', metric_roles, ...
                      'symbol', metric_symbols, 'meaning', metric_meanings, ...
                      'unit', metric_units, 'value_kind', metric_kinds);

figure('Visible', 'off');
bar(reshape(x, 2, 2));
xlabel('仓库'); ylabel('运输量（吨）');
title('运输方案'); legend({'需求点1', '需求点2'}, 'Location', 'best');
exportgraphics(gcf, 'matlab_smoke_allocation.png', 'Resolution', 120);
close(gcf);

% Keep only contract metrics so enrichment is deterministic and offline.
clear A Aeq b beq cost demand exitflag fval lb metric_kinds metric_meanings ...
      metric_names metric_roles metric_symbols metric_units options supply x;

%% === AUTO-EXPORT: Ground truth results for paper writing (Agent4) ===
fprintf('=== GROUND_TRUTH_EXPORT_START ===\n');
results_summary = struct();
results_summary.algorithms_used = algo_names;
results_summary.key_metrics = struct();
var_list = who; captured = 0;
for vi = 1:length(var_list)
    vname = var_list{vi};
    if any(strcmp(vname, {'results_summary','results_meta','i','j','k','vi', ...
                         'vname','var_list','captured','iter','idx','ans','options'}))
        continue;
    end
    try
        val = eval(vname);
        if isscalar(val) && isnumeric(val) && isreal(val) && ~isnan(val)
            results_summary.key_metrics.(vname) = val;
            captured = captured + 1;
        end
    catch
    end
end
try
    elapsed_s = toc;
    if elapsed_s > 0, results_summary.execution_time_s = elapsed_s; end
catch
end
results_summary.results_meta = results_meta;
json_str = jsonencode(results_summary);
fid = fopen('results_summary.json', 'w');
assert(fid > 0, 'SmokeTest:ExportFailed', 'Cannot open results_summary.json.');
fprintf(fid, '%s', json_str);
fclose(fid);
fprintf('results_summary.json exported (%d metrics)\n', captured);
fprintf('=== GROUND_TRUTH_EXPORT_DONE ===\n');
