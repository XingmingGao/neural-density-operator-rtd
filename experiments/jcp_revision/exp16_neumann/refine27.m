function out=refine27(post)
% Supplementary quadrature only. No replacement of the uniform-grid tables.
p=config17;
s=load(fullfile(post,'complete.mat')); M=s.M;
raw=load(fullfile(post,'input_states.mat'));
assert(isequaln(raw.M,M(:,raw.M.Properties.VariableNames)));
out=fullfile(post,"refined_"+string(datetime('now','Format','yyyyMMdd_HHmmss_SSS')));
assert(~isfolder(out)); mkdir(out);
flags=M.has_state & ~M.current_ok;
M.intervals=80000*double(M.has_state);
M.J_coarse=M.J40;
M=removevars(M,'J40');
log=table;
for row=unique(M.source_row(flags))'
    d=rtd_device(p.ef(M.curve(row)+1)); idx=M.source_row==row;
    assert(all(flags(idx)) && all(M.ef(idx)==M.ef(row)));
    prev=M.J(row); consecutive=0;
    for n=80000*2.^(1:7)
        a=flux27(d,raw.U(:,row),M.mV(row)/1000,n);
        assert(abs(prev-a.Jhalf)<1e-10*max(abs(prev),1e-12));
        log=[log;table(row,n,a.J,a.Jhalf,a.current_gap,a.current_ok,...
            'VariableNames',{'row','intervals','J','coarse','gap','ok'})]; %#ok<AGROW>
        prev=a.J;
        if a.current_ok, consecutive=consecutive+1; else, consecutive=0; end
        if consecutive>=2, break; end
    end
    assert(consecutive>=2);
    M.intervals(idx)=n; M.J(idx)=a.J; M.J_coarse(idx)=a.Jhalf;
    M.current_gap(idx)=a.current_gap; M.current_ok(idx)=a.current_ok; M.T_max(idx)=a.T_max;
    fprintf('Row %d, %d intervals, gap %.3g\n',row,n,a.current_gap);
    writetable(log,fullfile(out,'grid_history.csv'));
end
assert(all(M.has_state==M.current_ok));
writetable(M(flags,["block","job","curve","mV","source_row","J","J_coarse","intervals","current_gap"]),...
    fullfile(out,'refined.csv'));
copyfile(fullfile(post,'input_states.mat'),fullfile(out,'input_states.mat'));
save16(char(fullfile(out,'complete.mat')),struct('M',M,'time',datetime('now'),'src',fileread(which('refine27'))));
fprintf('REFINEMENT_COMPLETE %s\n',out);
metrics27(out);
end
