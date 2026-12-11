function metadata = p0_checkpoint_metadata()
%P0_CHECKPOINT_METADATA Return and verify the single allowed P0 checkpoint.

persistent cached
if isempty(cached)
    code_dir = fileparts(mfilename("fullpath"));
    p0_root = fileparts(code_dir);
    checkpoint_path = fullfile( ...
        p0_root, "checkpoints", "mlp_offline_best", ...
        "overall_best_n_operator_full.pt");
    if strlength(string(getenv("RTD_MLP_CHECKPOINT"))) > 0
        checkpoint_path = string(getenv("RTD_MLP_CHECKPOINT"));
    end
    expected_sha256 = ...
        '583303558699AA7A3C3FBABC2427771BB77026C98E830A331358E1ABCB38FD01';

    if ~isfile(checkpoint_path)
        error("p0_checkpoint_metadata:checkpointNotFound", ...
            "Required P0 checkpoint is missing: %s", checkpoint_path);
    end

    actual_sha256 = compute_sha256(checkpoint_path);
    if ~strcmp(actual_sha256, expected_sha256)
        error("p0_checkpoint_metadata:hashMismatch", ...
            "P0 checkpoint SHA256 mismatch. Expected %s, got %s.", ...
            expected_sha256, actual_sha256);
    end

    cached = struct();
    cached.checkpoint_role = 'offline_best';
    cached.checkpoint_path = char(checkpoint_path);
    cached.checkpoint_sha256 = expected_sha256;
    cached.checkpoint_seed = 49;
    cached.model_class = 'MLPDensityNet';
    cached.model_config = struct( ...
        "n_points", 136, "hidden", 512, "num_layers", 4);
    cached.dataset_path_or_digest = ...
        'density_dataset_Nd.pt; archived metadata digest verified';
end
metadata = cached;
end

function value = compute_sha256(path)
digest = javaMethod("getInstance", ...
    "java.security.MessageDigest", "SHA-256");
file_id = fopen(path, "rb");
if file_id < 0
    error("p0_checkpoint_metadata:checkpointReadFailed", ...
        "Unable to read checkpoint: %s", path);
end
cleaner = onCleanup(@() fclose(file_id));
while true
    chunk = fread(file_id, 4 * 1024 * 1024, "*uint8");
    if isempty(chunk)
        break;
    end
    digest.update(chunk);
end
bytes = typecast(digest.digest(), "uint8");
value = upper(reshape(dec2hex(bytes, 2).', 1, []));
end
