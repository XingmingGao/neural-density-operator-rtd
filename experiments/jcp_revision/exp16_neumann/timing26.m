function timing26(tag,trial)
% Independent repetitions. The original half-step and mixed solvers keep
% their original timer boundaries and continuation arithmetic.
tag=string(tag); assert(ismember(tag,["aa","half","short"]));
assert(maxNumCompThreads==1,'Use -singleCompThread');
p=config17; home=fullfile(p.root,'run08'); folder=fullfile(home,tag);
if ~isfolder(folder), mkdir(folder); end
tests=fullfile(folder,'trial','complete.mat');
if trial, dest=fullfile(folder,'trial'); else, dest=fullfile(folder,'full'); end
if ~isfolder(dest), mkdir(dest); end
marker=char(fullfile(dest,'complete.mat'));
assert(~isfile(marker),'Already complete');
methods=["TMM","tmm"; "FNO_50","pure"; "C_50","pure"; "FNO_1","pure"; ...
    "C_1","pure"; "FNO_2","pure"; "C_2","pure"];
rule="half"; grid=0:10:350; curves=0:3; passes=3;
if tag=="aa"
    rule="aa_aitken";
    methods=[methods;"TMM","poly";"FNO_50","rank";"C_50","rank"; ...
        "FNO_50","warm2";"FNO_50","warm3";"FNO_50","warm4"];
elseif tag=="short"
    grid=0:10:50;
    methods=[methods(1:3,:);"FNO_50","gd";"FNO_50","dc";"FNO_50","cc"; ...
        "FNO_50","fixed1";"FNO_50","fixed10"];
end
if trial, grid=0:10:20; curves=0; passes=1; end
seed=26016; rng(seed,'twister');
t=load(fullfile(p.original,'dataset.mat'),'st'); st=t.st;
ids=unique(methods(:,1),'stable'); models=struct; weights=struct;
for id=ids'
    if id=="TMM", models.TMM=[]; continue; end
    models.(id)=network17(id,false);
    meta=jsondecode(fileread(fullfile(p.original,'models',id,'done.json')));
    assert(meta.epochs==1500 && string(meta.key.job)==id);
    weights.(id)=meta.weights;
end
assert(double(py.torch.get_num_threads())==1);
cfg=struct('methods',methods,'tag',tag,'rule',rule,'st',st,'seed',seed,'weights',weights,...
    'release',version,'threads',maxNumCompThreads,'processor',getenv('PROCESSOR_IDENTIFIER'),...
    'python',p.py,'torch',char(py.getattr(py.importlib.import_module('torch'),'__version__')),...
    'nn',fileread(fullfile(p.root,'nn16.py')));
for key=["timing26","config16","config17","features16","solve_path16","schedule16",...
        "iterate16","call16","network16","network17","solve17","mix17","control24",...
        "rtd_density","rtd_device","rtd_step","rtd_wave","rtd_current","transport_frame","endpoint16"]
    cfg.(key)=fileread(which(key));
end
if ~trial
    smoke=load(tests,'cfg','M');
    assert(isequaln(smoke.cfg,cfg) && all(smoke.M.match) && height(smoke.M)==3*size(methods,1));
end
file=char(fullfile(dest,'config.mat'));
if isfile(file), assert(isequaln(cfg,load(file))); else, save16(file,cfg); end
M=table;
for rep=1:passes
    passdir=fullfile(dest,"p"+rep);
    for c=curves
        d=rtd_device(p.ef(c+1)); zero=zeros(size(d.x));
        rtd_density(d,zero,0,2);
        for j=randperm(size(methods,1))
            job=methods(j,1); route=methods(j,2); model=models.(job);
            path16=rule=="half" && ismember(route,["tmm","pure"]);
            fixed=startsWith(route,"fixed");
            arm=job+"__"+rule+"__"+route;
            root=fullfile(passdir,arm); if ~isfolder(root), mkdir(root); end
            if path16
                clone=p; clone.data=root; clone.bias{c+1}=grid;
                solve_path16(clone,c+1,false,job,model,st,false);
            elseif job~="TMM"
                call16(model,features16(d,zero,0,st),st);
            end
            last=0; prev=zero; history=[]; rows=table;
            for b=grid
                V=b/1000; name=sprintf('c%d_b%03d.mat',c,b);
                if path16
                    rel=fullfile('paths','coarse',job,"c"+c,sprintf('b%03d.mat',b));
                    s=load(fullfile(root,rel)); old=load(fullfile(p.original,rel));
                    a=s.a; a.ok=a.passed; a.endpoint=s.endpoint; a.seconds=s.ms/1000;
                    a.TMM=a.calls*(job=="TMM"); a.NN=a.calls*(job~="TMM");
                    ref=old.a; ref.ok=ref.passed; ref.endpoint=old.endpoint;
                    ref.TMM=ref.calls*(job=="TMM"); ref.NN=ref.calls*(job~="TMM");
                    assert(old.job==job && old.from==s.from && s.V==V);
                else
                    start=prev-(V-last)*d.q*d.ramp;
                    file=char(fullfile(root,name));
                    if isfile(file)
                        x=load(file); a=x.a; history=x.history;
                        assert(isequal(a.start,start) && x.job==job && x.route==route && x.rep==rep);
                    else
                        if fixed
                            [a,history]=control24(d,V,start,route,model,st,history,false);
                        else
                            [a,history]=solve17(d,V,start,rule,route,model,st,history);
                        end
                        save16(file,struct('a',a,'history',{history},'rep',rep,'job',job,'route',route));
                    end
                    if fixed
                        src=fullfile(p.root,'run07','extras','p1',route,name);
                    else
                        stage="core";
                        if ismember(job,["FNO_1","C_1","FNO_2","C_2"]), stage="variants"; end
                        src=fullfile(p.data,'mixed',stage,arm,name);
                    end
                    old=load(src,'a'); ref=old.a;
                    if a.ok, prev=a.U; last=V; end
                end
                assert(a.V==V && ref.V==V && a.seconds>0 && isfinite(a.seconds));
                gap=norm(a.U-ref.U,inf)/d.ev;
                match=a.status==ref.status && a.ok==ref.ok && a.updates==ref.updates && ...
                    a.NN==ref.NN && a.TMM==ref.TMM && gap<1e-9;
                if a.ok
                    assert(a.r<1e-6 && abs(a.net)<1e-5 && a.endpoint.v(1)==0);
                    if route~="pure", assert(a.audit<1e-6 && abs(a.auditNet)<1e-5); end
                    match=match && a.endpoint.current_ok==ref.endpoint.current_ok && ...
                        (~a.endpoint.current_ok || abs(a.endpoint.J-ref.endpoint.J)<=1e-8*max(1,abs(ref.endpoint.J)));
                end
                rows=[rows;table(rep,job,route,c,b,a.status,a.ok,a.updates,a.TMM,a.NN,a.seconds,gap,match,...
                    'VariableNames',{'pass','job','method','curve','mV','status','ok','updates','TMM',...
                    'NN','solve_s','gap_eV','match'})]; %#ok<AGROW>
            end
            M=[M;rows]; %#ok<AGROW>
            writetable(M,fullfile(dest,'attempts.csv'));
            fprintf('%s %s p%d c%d %s %s: %d/%d %.3f s mismatches=%d\n',char(datetime('now')),...
                tag,rep,c,job,route,nnz(rows.ok),height(rows),sum(rows.solve_s),nnz(~rows.match));
            if trial, assert(all(rows.match),'Trial mismatch: %s',arm); end
        end
    end
end
n=numel(curves)*numel(grid);
assert(height(M)==n*passes*size(methods,1));
assert(height(unique(M(:,1:5)))==height(M));
S=table;
for rep=1:passes
    m=M(M.pass==rep,:);
    get=@(j) sortrows(m(m.job==methods(j,1) & m.method==methods(j,2),:),["curve","mV"]);
    ref=get(1); assert(height(ref)==n && all(ref.ok));
    shared=true(n,1);
    for j=1:size(methods,1)
        a=get(j); assert(isequal(ref(:,4:5),a(:,4:5)));
        shared=shared & a.ok;
    end
    for j=1:size(methods,1)
        a=get(j); method=methods(j,2); job=methods(j,1);
        S=[S;table(rep,job,method,n,nnz(a.ok),nnz(shared),sum(a.TMM),sum(a.NN),sum(a.solve_s),...
            sum(a.solve_s(shared)),sum(ref.solve_s(shared))/sum(a.solve_s(shared)),...
            sum(ref.solve_s)/sum(a.solve_s),nnz(~a.match),...
            'VariableNames',{'pass','job','method','n','ok','common','TMM','NN','all_s','common_s',...
            'common_gain','all_gain','mismatches'})]; %#ok<AGROW>
    end
end
writetable(S,fullfile(dest,'passes.csv'));
assert(all(M.match),'Differences from original endpoints: inspect attempts.csv before publication');
save16(marker,struct('cfg',cfg,'M',M,'S',S,'trial',trial,'time',datetime('now')));
fprintf('TIMING_COMPLETE %s trial=%d rows=%d\n',tag,trial,height(M));
end
