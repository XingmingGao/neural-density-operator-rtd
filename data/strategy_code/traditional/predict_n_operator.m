function nx = predict_n_operator(u, nd_heavy, x_over_L)
%PREDICT_N_OPERATOR Predict electron density n(x) from potential u(x).
%
% MLP checkpoints are trained on a fixed reference grid. The Python bridge
% automatically interpolates u(x) to the training grid and interpolates the
% predicted n(x) back to the MATLAB grid. For the multi-Ef/Nd model, pass
% raw heavy doping density, for example:
%
%   nx = predict_n_operator(u, NX(1));
%
% If the MATLAB grid is not uniform, pass normalized coordinates:
%
%   nx = predict_n_operator(u, NX(1), x_over_L);

persistent predictor np

bridge_dir = fileparts(mfilename("fullpath"));
python_exe = "D:\Users\Administrator\anaconda3\envs\neuralops\python.exe";

candidate_paths = {
    fullfile(bridge_dir, "mlp_n_operator_hparam_sweep_Nd", "overall_best_n_operator_full.pt")
    fullfile(bridge_dir, "mlp_n_operator_runs_Nd", "best_n_operator_full.pt")
    fullfile(bridge_dir, "mlp_n_operator_hparam_sweep_JX1", "overall_best_n_operator_full.pt")
    fullfile(bridge_dir, "mlp_n_operator_runs_JX1", "best_n_operator_full.pt")
    fullfile(bridge_dir, "n_operator_hparam_sweep_Nd", "overall_best_n_operator_full.pt")
    fullfile(bridge_dir, "n_operator_runs_Nd", "best_n_operator_full.pt")
    fullfile(bridge_dir, "n_operator_runs_JX1", "best_n_operator_full.pt")
};

checkpoint_path = "";
for kk = 1:numel(candidate_paths)
    if isfile(candidate_paths{kk})
        checkpoint_path = candidate_paths{kk};
        break;
    end
end
if checkpoint_path == ""
    error("predict_n_operator:checkpointNotFound", ...
        "No n-operator checkpoint found in %s.", bridge_dir);
end

if isempty(predictor)
    pe = pyenv;
    if pe.Status == "NotLoaded"
        pyenv("Version", python_exe);
    end

    if count(py.sys.path, bridge_dir) == 0
        insert(py.sys.path, int32(0), bridge_dir);
    end

    bridge = py.importlib.import_module("n_operator_matlab_bridge");
    bridge = py.importlib.reload(bridge);
    predictor = bridge.make_predictor(checkpoint_path, "auto");
    np = py.importlib.import_module("numpy");
    fprintf("Loaded n-operator checkpoint: %s\n", checkpoint_path);
end

u_row = reshape(double(u), 1, []);
u_py = np.asarray(u_row, pyargs("dtype", "float32"));

has_nd = nargin >= 2 && ~isempty(nd_heavy);
has_x = nargin >= 3 && ~isempty(x_over_L);

if has_x
    x_row = reshape(double(x_over_L), 1, []);
    x_py = np.asarray(x_row, pyargs("dtype", "float32"));
end

if has_nd && has_x
    n_py = predictor.predict(u_py, double(nd_heavy), x_py);
elseif has_nd
    n_py = predictor.predict(u_py, double(nd_heavy));
elseif has_x
    n_py = predictor.predict(u_py, py.None, x_py);
else
    n_py = predictor.predict(u_py);
end

nx = double(n_py);
nx = reshape(nx, size(u));

end
