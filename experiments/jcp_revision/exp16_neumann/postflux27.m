function output=postflux27(checkdir,workers)
% Process the trials used by the paper, never invoking a nonlinear solve.
% Run check_flux27 separately and inspect its diagnostics before this step.
if nargin<2, workers=6; end
assert(isscalar(workers) && workers>=1 && workers==fix(workers));
p=config17; check=load(fullfile(checkdir,'complete.mat'));
assert(height(check.M)==3 && all(check.M.flux_defect<1e-8 & check.M.reciprocity_defect<1e-8));
for id=string(fieldnames(check.src))'
    assert(isequal(check.src.(id),fileread(which(id))),'Changed after pilot: %s',id);
end
output=fullfile(checkdir,'post');
if ~isfolder(output), mkdir(output); end
done=char(fullfile(output,'complete.mat')); assert(~isfile(done),'Postprocessing already complete');
cfg=p; cfg.data=output;
freeze16(cfg,"flux",["postflux27","inputs27","config16","config17","rtd_device",...
    "transmission27","flux27","transport_frame","rtd_wave","build_stage2_refined_device"]);
[M,U]=inputs27(p);
eligible=find(M.has_state);
% Equality here means exactly the same energy, bias and all 136 unknowns.
[~,pick,map]=unique([M.ef(eligible),M.mV(eligible),U(:,eligible).'],'rows','stable');
idx=eligible(pick); n=numel(idx); M.source_row=nan(height(M),1);
M.source_row(eligible)=idx(map);
file=char(fullfile(output,'input_states.mat'));
if isfile(file)
    old=load(file);
    assert(isequaln(old.M,M) && isequaln(old.U,U),'Stored terminal inputs have changed');
else
    save16(file,struct('M',M,'U',U));
end
fprintf('FLUX_PLAN %d distinct states from %d eligible records\n',n,numel(eligible));
D=cell(6,1);
for j=1:6, D{j}=rtd_device(p.ef(j)); end
if workers>1
    pool=gcp('nocreate');
    if isempty(pool), pool=parpool('Processes',workers); end
    assert(pool.NumWorkers==workers);
else
    workers=0; % Serial parfor for environments without a parallel pool.
end
fields=["J","J40","current_gap","current_ok","T_max","right_eV","left_eV"];
values=nan(n,numel(fields));
for first=1:48:n
    range=first:min(first+47,n);
    src=idx(range); b=M.mV(src); c=M.curve(src); u=U(:,src);
    name=char(fullfile(output,sprintf('chunk_%05d.mat',first)));
    if isfile(name)
        s=load(name); assert(isequal(s.src,src)); rows=s.rows;
    else
        rows=nan(numel(src),numel(fields));
        parfor (j=1:numel(src),workers)
            z=flux27(D{c(j)+1},u(:,j),b(j)/1000);
            rows(j,:)=[z.J,z.Jhalf,z.current_gap,z.current_ok,z.T_max,z.right_eV,z.left_eV];
        end
        save16(name,struct('rows',rows,'src',src));
    end
    assert(isequal(size(rows),[numel(src) numel(fields)]) && all(isfinite(rows(:,1:4)),'all'));
    values(range,:)=rows;
    fprintf('%s FLUX_PROGRESS %d/%d\n',char(datetime('now')),range(end),n);
end
for j=1:numel(fields)
    a=nan(height(M),1); a(eligible)=values(map,j); M.(fields(j))=a;
end
M.current_ok=M.has_state & M.current_ok==1;
assert(all(M.J(M.has_state & M.mV==0)==0));
assert(all(M.current_ok==(M.has_state & M.current_gap<1e-4 & (M.mV==0 | M.J>0))));
for j=1:height(check.M)
    row=M(M.block=="aa_aitken" & M.job==check.M.job(j) & M.curve==0 & M.mV==120,:);
    assert(height(row)==1 && abs(row.J/check.M.J(j)-1)<1e-11);
end
writetable(M,fullfile(output,'currents.csv'));
save16(done,struct('M',M,'distinct',n,'time',datetime('now')));
fprintf('FLUX_POST_COMPLETE %d records, %d positive-bias quadrature flags\n',...
    height(M),nnz(M.has_state & M.mV>0 & ~M.current_ok));
end
