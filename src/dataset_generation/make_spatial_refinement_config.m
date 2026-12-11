function cfg = make_spatial_refinement_config(mode)
%MAKE_SPATIAL_REFINEMENT_CONFIG Configuration for refined-grid data generation.

if nargin < 1
    mode = "smoke";
end
mode = string(mode);

cfg = struct();
cfg.Mode = mode;

% Device and physics settings inherited from the Stage 2 MATLAB program.
cfg.LengthNm = 135;
cfg.BarrierHeight = 0.3;
cfg.ErrorTolerance = 1e-6;
cfg.MaxUpdates = 201;
cfg.FirstDamping = 1.0;
cfg.Damping = 0.5;
cfg.UseRandomDamping = true;%false;
cfg.RandomSeed = 42;
cfg.ComputeCurrent = false;
cfg.SaveOutputSummary = true;

% Bias continuation: after the first bias, use the previous converged
% potential plus the linear increment induced by the next bias step.
cfg.UseBiasContinuation = true;

switch mode
    case "smoke"
        cfg.GridFactors = 2;
        cfg.EfValues = 0.045;
        cfg.Biases = 0:0.01:0.02;
        cfg.MaxUpdates = 8;
        cfg.ComputeCurrent = false;
    case "dx1_train"
        cfg.GridFactors = 1;
        cfg.EfValues = [0.01 0.015 0.02,0.025, 0.25];
        cfg.Biases = 0:0.01:0.30;
        cfg.ComputeCurrent = false;
    case "dx1_dense_ef"
        cfg.GridFactors = 1;
        cfg.EfValues = 0.03:0.005:0.145;
        cfg.Biases = 0:0.01:0.40;
        cfg.ComputeCurrent = false;
    case "dx2_train"
        cfg.GridFactors = 2;
        cfg.EfValues = [0.03 0.04 0.05 0.06 0.08 0.10 0.12 0.14];
        cfg.Biases = 0:0.01:0.30;
        cfg.ComputeCurrent = false;
    otherwise
        error('Unknown MODE: %s', mode);
end
end
