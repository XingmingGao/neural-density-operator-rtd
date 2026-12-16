function extension17(smoke)
arguments
    smoke logical = false
end
p=config17; data=load(fullfile(p.original,'dataset.mat'),'st','X','group','n','id');
jobs=p.jobs;
if smoke, jobs=jobs(1:4); end
if ~smoke
    freeze16(p,"extra_eval",["extension17","config17","network17","scan16","solve_path16",...
        "schedule16","endpoint16","call16","features16","transport_frame","iterate16","rtd_step",...
        "rtd_current","rtd_density","rtd_wave","rtd_device","config16"]);
end
for job=jobs
    if ~smoke
        fprintf('%s waiting for %s\n',char(datetime('now')),job);
        wait=tic;
        while ~isfile(fullfile(p.data,'models',job,'done.json'))
            assert(toc(wait)<86400,'Training incomplete after 24 hours'); pause(20);
        end
    end
    model=network17(job,smoke);
    ix=find(data.group==3);
    if smoke, ix=ix(1:3); end
    pred=zeros(numel(ix),136);
    for b=1:128:numel(ix)
        i=b:min(b+127,numel(ix));
        [pred(i,:),raw]=call16(model,data.X(ix(i),:,:),data.st);
        if startsWith(job,"A"), assert(all(raw>0,'all')); end
    end
    assert(all(isfinite(pred),'all'));
    if smoke
        for b=1:3
            y=call16(model,data.X(ix(b),:,:),data.st);
            assert(norm(y-pred(b,:))<1e-4*norm(y));
        end
        fprintf('%s: smoke OK\n',job);
        continue
    end
    w=ones(136,1); w([1 end])=.5;
    gap=pred-data.n(ix,:);
    l2=vecnorm(gap,2,2)./vecnorm(data.n(ix,:),2,2);
    q=abs(gap*w)./(data.n(ix,:)*w);
    stats=table(ix,data.id(ix),l2,q,'VariableNames',{'state','case_id','density_rel','charge_rel'});
    writetable(stats,fullfile(p.data,'models',job,'offline.csv'));
    if job=="MLP_49"
        orig=readtable(fullfile(p.original,'models',job,'offline.csv'));
        fprintf('MLP(1500) vs MLP(1000): maximum absolute offline difference %.6g\n',max(abs(orig.density_rel-l2)));
    end
    for mode=[false true]
        curves=1:6; label="coarse"; target=256;
        if mode, curves=[1 5]; label="fine"; target=107; end
        rows=table;
        for j=curves
            rows=[rows;solve_path16(p,j,mode,job,model,data.st,false)]; %#ok<AGROW>
        end
        assert(height(rows)==target);
        writetable(rows,fullfile(p.data,'paths',job+"_"+label+".csv"));
        fprintf('%s %s %d/%d converged\n',job,label,nnz(rows.converged),target);
    end
end
if ~smoke
    disp('EXTENSION_SCANS_COMPLETE');
end
end
