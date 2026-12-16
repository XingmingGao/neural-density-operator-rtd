function supplement19(smoke)
% S1: three paired seeds per architecture, plus the longer cosine schedules.
% The curve_* replication runs supply training diagnostics, not main numbers.
if nargin<1, smoke=false; end
p=config17; p.data=fullfile(p.root,'run04');
part="models"; if smoke, part="trial"; end
out=fullfile(p.data,'evaluate',part);
if ~isfolder(out), mkdir(out); end
if ~smoke
    freeze16(p,"eval",["supplement19","solve_path16","schedule16","endpoint16","call16","features16",...
        "transport_frame","iterate16","rtd_step","rtd_current","rtd_wave","rtd_device","config16","config17"]);
end
t=load(fullfile(p.original,'dataset.mat'),'st','X','n','id','group'); st=t.st;
env=pyenv;
if env.Status=="NotLoaded", pyenv('Version',p.py,'ExecutionMode','OutOfProcess'); end
insert(py.sys.path,int32(0),p.root);
module=py.importlib.import_module('nn19');
assert(strcmpi(char(py.str(module.ROOT)),p.data));
if ~smoke, assert(isfile(fullfile(p.data,'evaluate','trial','pass.mat'))); end
jobs=string(cellfun(@char,cell(py.list(module.JOBS)),'UniformOutput',false));
assert(numel(jobs)==10);
p.data=out;
ref=readtable(fullfile(p.original,'paths','TMM_coarse.csv'),'TextType','string');
ref=ref(ref.stratum=="baseline",:);
Z=table; A=table;
for job=jobs(:)'
    dir1=fullfile(p.root,'run04',part,job);
    metaFile=fullfile(dir1,'done.json');
    t0=tic;
    while ~isfile(metaFile)
        assert(~smoke && toc(t0)<86400,'Missing supplement %s',job); pause(30);
    end
    m=jsondecode(fileread(metaFile)); h=jsondecode(fileread(fullfile(dir1,'history.json')));
    assert(m.key.smoke==smoke && string(m.key.run)==job && numel(h)==m.epochs);
    assert(m.epochs==2*smoke+(~smoke)*(1500+500*startsWith(job,"cos_")));
    assert(isequal([h.epoch],1:m.epochs) && all(isfinite([h.train]+[h.validation]+[h.physical]+[h.train_physical])));
    if startsWith(job,"cos_")
        assert(all(diff([h.lr])<0));
    else
        assert(all([h.lr]==h(1).lr));
    end
    rules=["validation","physical"];
    if ~startsWith(job,"dual_"), rules="validation"; end
    for rule=rules
        name=job+"_"+rule;
        model=module.Predictor(char(job),char(rule),logical(smoke));
        [~,best]=min([h.(rule)]);
        assert(best==m.best.(rule).epoch);
        if startsWith(job,"curve_") && ~smoke
            fprintf('Learning history control %s exact match: %d\n',job,m.original_match);
            continue
        end
        ix=find(t.group==3); if smoke, ix=ix(1:3); end
        pred=nan(numel(ix),136);
        for b=1:128:numel(ix)
            j=b:min(b+127,numel(ix));
            pred(j,:)=call16(model,t.X(ix(j),:,:),st);
        end
        assert(all(isfinite(pred),'all') && all(pred>=0,'all'));
        w=ones(136,1); w([1 end])=.5;
        dx=pred-t.n(ix,:);
        nr=vecnorm(dx,2,2)./vecnorm(t.n(ix,:),2,2);
        qr=abs(dx*w)./(t.n(ix,:)*w);
        if smoke
            for j=1:3
                q=call16(model,t.X(ix(j),:,:),st);
                assert(norm(q-pred(j,:))<1e-4*max(norm(q),1e-10));
            end
            fprintf('Supplement inference: %s verified\n',name);
            continue
        end
        off=table(ix,t.id(ix),nr,qr,'VariableNames',{'state','case_id','n_rel','Q_rel'});
        writetable(off,fullfile(out,name+"_offline.csv"));
        target=p;
        for k=1:4, target.bias{k}=0:10:350; end
        a=table;
        for k=1:4, a=[a;solve_path16(target,k,false,name,model,st,false)]; end %#ok<AGROW>
        assert(height(a)==144 && isequal(a(:,["curve","mV"]),ref(:,["curve","mV"])));
        a.pair=a.converged & ref.converged;
        a.Urel=nan(height(a),1); a.Jrel=a.Urel;
        for i=find(a.pair)'
            sub=fullfile("c"+a.curve(i),sprintf('b%03d.mat',a.mV(i)));
            e=load(fullfile(out,'paths','coarse',name,sub),'endpoint');
            f=load(fullfile(p.original,'paths','coarse','TMM',sub),'endpoint');
            assert(e.endpoint.v(1)==0 && f.endpoint.v(1)==0);
            a.Urel(i)=norm(e.endpoint.v-f.endpoint.v)/norm(f.endpoint.v);
            if a.mV(i)>0 && a.current_ok(i) && ref.current_ok(i)
                a.Jrel(i)=abs(e.endpoint.J/f.endpoint.J-1);
            end
        end
        writetable(a,fullfile(out,name+"_bench.csv"));
        A=[A;a]; %#ok<AGROW>
        Z=[Z;table(job,rule,best,mean(nr),mean(qr),nnz(a.converged),nnz(a.pair),nnz(isfinite(a.Jrel)),...
            mean(a.Urel,'omitnan'),mean(a.Jrel,'omitnan'),'VariableNames',{'run','rule','epoch','n_mean','Q_mean',...
            'passed','pairs','J_pairs','U_mean','J_mean'})]; %#ok<AGROW>
        writetable(Z,fullfile(out,'summary.csv'));
    end
end
if ~smoke
    assert(height(Z)==14 && height(A)==14*144);
    writetable(A,fullfile(out,'matched.csv'));
end
save16(char(fullfile(out,'pass.mat')),struct('jobs',jobs,'smoke',smoke,'time',datetime('now')));
fprintf('SUPPLEMENT_EVALUATED smoke=%d\n',smoke);
end
