function output=summarize26(scope,batch)
% Separate repeated continuation checks from serial wall-clock measurements.
if nargin==0, scope="all"; end
if nargin<2, batch=""; end
batch=string(batch); proof=table;
scope=string(scope); assert(ismember(scope,["all","panels"]));
p=config17; root=fullfile(p.root,'run08');
out=fullfile(root,scope+"_"+string(datetime('now','Format','yyyyMMdd_HHmmss_SSS')));
panel=table; per=table; summary=table;
for stage=["ranking","confirmation","subset","original","classical"]
    path=fullfile(p.root,'run07',stage);
    a=load(fullfile(path,'complete.mat')); m=a.rows; s=a.summary;
    assert(a.stage==stage && strcmp(a.control,fileread(which('control24'))) && strcmp(a.panel,fileread(which('panel24'))));
    n=144; passes=1; curves=0:3;
    if stage=="subset", n=108; passes=2; curves=[0 2 3]; end
    manifest=load(fullfile(path,'manifest.mat'));
    assert(isequal(manifest.curves,curves) && manifest.passes==passes);
    assert(height(s)==passes*numel(manifest.routes) && height(m)==n*height(s));
    assert(height(unique(m(:,1:4)))==height(m));
    assert(all(m.r(m.ok)<1e-6 & abs(m.net(m.ok))<1e-5 & m.r3(m.ok)<1e-6 & abs(m.net3(m.ok))<1e-5));
    for i=1:height(s)
        x=m(m.pass==s.pass(i) & m.method==s.method(i),:);
        assert(ismember(s.method(i),manifest.routes) && height(x)==n && ...
            isequal(sort(x.curve*1000+x.mV),reshape((0:10:350)'+1000*curves,[],1)));
        assert(s.accepted(i)==nnz(x.ok) && s.TMM(i)==sum(x.TMM) && s.NN(i)==sum(x.NN));
    end
    s.stage=repmat(stage,height(s),1);
    panel=[panel;s(:,["stage","pass","method","attempts","accepted","TMM","NN","fixed",...
        "fallback","inner_pass","inner_budget","U_mean","U_max","J_mean","J_max"])]; %#ok<AGROW>
end
if scope=="all"
    for tag=["aa","half","short"]
        trial=load(fullfile(root,tag,'trial','complete.mat'));
        data=load(fullfile(root,tag,'full','complete.mat'));
        M=data.M; cfg=data.cfg; methods=cfg.methods;
        if batch~=""
            [M,selection]=verified28(root,batch,tag,data);
            proof=[proof;selection]; %#ok<AGROW>
        end
        assert(isequaln(cfg,trial.cfg) && cfg.threads==1 && ...
            data.trial==false && trial.trial && tag==cfg.tag && all(M.match) && all(trial.M.match));
        assert(all(isfinite(M.solve_s) & M.solve_s>0));
        n=144; if tag=="short", n=24; end
        assert(height(M)==3*n*size(methods,1) && height(unique(M(:,1:5)))==height(M));
        for r=1:3
            x=M(M.pass==r,:); id=x.curve*(n/4)+x.mV/10+1;
            assert(isequal(unique(id),(1:n)'));
            common=accumarray(id,double(x.ok),[n,1],@sum)==size(methods,1);
            if r==1, keep=common; else, assert(isequal(common,keep)); end
            assert(any(common));
            if tag=="aa", assert(nnz(common)==143); end
            if tag=="half", assert(nnz(common)==119); end
            x.shared=common(id);
            ref=x(x.job=="TMM" & x.method=="tmm",:);
            assert(height(ref)==n && all(ref.ok));
            for j=1:size(methods,1)+2*(tag~="short")
                if j<=size(methods,1)
                    job=methods(j,1); method=methods(j,2);
                    y=x(x.job==job & x.method==method,:); k=1;
                else
                    job="FNO"; if j>size(methods,1)+1, job="C"; end
                    method="mean3";
                    y=x(startsWith(x.job,job+"_") & x.method=="pure",:); k=3;
                end
                assert(height(y)==k*n && nnz(y.shared)==k*nnz(common) && all(y.ok(y.shared)));
                t=sum(y.solve_s)/k; tp=sum(y.solve_s(y.shared))/k;
                gp=sum(ref.solve_s(ref.shared))/tp; g=sum(ref.solve_s)/t;
                per=[per;table(tag,job,method,r,n,nnz(common),k,nnz(y.ok),sum(y.TMM)/k,...
                    sum(y.NN)/k,tp,t,gp,g,'VariableNames',{'block','job','method','pass','attempts_per_seed',...
                    'shared','seeds','passed_total','TMM','NN','shared_s','all_s','shared_gain','all_gain'})]; %#ok<AGROW>
            end
        end
    end
    labels=unique(per(:,1:3),'stable');
    for i=1:height(labels)
        z=per(ismember(per(:,1:3),labels(i,:)),:);
        assert(height(z)==3 && all(z.passed_total==z.passed_total(1)));
        row=z(1,[1:3,5:10]);
        for field=["shared_s","all_s","shared_gain","all_gain"]
            row.(field)=median(z.(field));
            row.(field+"_min")=min(z.(field)); row.(field+"_max")=max(z.(field));
        end
        summary=[summary;row]; %#ok<AGROW>
    end
    logs=dir(fullfile(root,'queue*.log'));
    assert(~isempty(logs),'Check the timing queue logs');
    for j=1:numel(logs)
        if batch~="" && strcmp(logs(j).name,'queue.log')
            assert(height(proof)==9 && all(contains(proof.source(proof.overlap>0),batch+"/")));
            continue
        end
        log=fileread(fullfile(root,logs(j).name));
        assert(isempty(regexp(log,'OVERLAP \w+ full','once')),...
            'Concurrent workloads recorded. Review affected timings before using the full summary.');
    end
end
mkdir(out); writetable(panel,fullfile(out,'panel_calls.csv'));
if scope=="all"
    writetable(per,fullfile(out,'by_pass.csv'));
    writetable(summary,fullfile(out,'timing.csv'));
    if batch~="", writetable(proof,fullfile(out,'sources.csv')); end
end
save16(char(fullfile(out,'complete.mat')),struct('scope',scope,'panel',panel,'per',per,...
    'summary',summary,'source',fileread(which('summarize26')),'time',datetime('now'),...
    'proof',proof,'batch',batch));
output=out;
fprintf('SUMMARY26_COMPLETE %s %s\n',scope,out);
end
