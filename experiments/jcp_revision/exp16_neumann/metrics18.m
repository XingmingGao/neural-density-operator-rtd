function out=metrics18(mode)
% Read-only reconstruction. No solver, model or plot calls.
% 'preview' includes complete scans only. 'final' requires all sources.
mode=string(mode);
assert(ismember(mode,["smoke","preview","final"]));
p=config17; old=config16;
strict=mode=="final"; smoke=mode=="smoke";
out=fullfile(p.root,'run03','reports',mode+"_"+string(datetime('now','Format','yyyyMMdd_HHmmss_SSS')));
assert(~isfolder(out)); mkdir(out);
fprintf('Report: %s\n',out);
S=struct; fixed=table; offline=table; waiting=strings(0,1);
assert(isfile(fullfile(p.original,'summary','complete.mat')));
if strict
    assert(contains(fileread(fullfile(p.data,'evaluation.log')),'EXTENSION_SCANS_COMPLETE'));
end
% Never mix the original 1000-epoch MLP with the extended model.
J=["TMM",setdiff(old.jobs,p.jobs,'stable'),p.jobs];
if smoke, J="TMM"; end
test=load(fullfile(p.original,'dataset.mat'),'group','id');
testidx=find(test.group==3); check="";
for job=J
    src=p.original;
    if ismember(job,p.jobs), src=p.data; end
    if job~="TMM"
        folder=fullfile(src,'models',job);
        if ~isfile(fullfile(folder,'offline.csv'))
            waiting(end+1,1)="offline/"+job; continue
        end
        m=jsondecode(fileread(fullfile(folder,'done.json')));
        assert(m.epochs==1500 && m.key.epochs==1500 && string(m.key.job)==job);
        h=m.key;
        if isfield(h,'parent_recipe'), h=h.parent_recipe; end
        if check=="", check=string(h.dataset); end
        assert(check==string(h.dataset));
        t=readtable(fullfile(folder,'offline.csv'));
        assert(isequal(t.state,testidx(:)) && isequal(t.case_id,test.id(testidx)) && all(isfinite(t.density_rel+t.charge_rel)));
        offline=[offline;table(job,m.epochs,m.best.epoch,m.best.validation,string(m.weights),height(t),...
            mean(t.density_rel),median(t.density_rel),mean(t.charge_rel),...
            'VariableNames',{'job','epochs','best','val','weights','states','mean_n','median_n','mean_Q'})]; %#ok<AGROW>
    end
    tab=fullfile(src,'paths',job+"_coarse.csv");
    if ~isfile(tab), waiting(end+1,1)="half/"+job; continue; end
    a=readtable(tab,'TextType','string');
    a=a(a.stratum=="baseline",:);
    n=144; if smoke, n=3; a=a(1:3,:); end
    assert(height(a)==n && all(a.job==job));
    method="pure"; if job=="TMM", method="tmm"; end
    name=job+"__half__"+method;
    Z=base(a.curve,a.mV,job,"half",method);
    for i=1:n
        d=load(fullfile(src,'paths','coarse',job,"c"+Z.curve(i),sprintf('b%03d.mat',Z.mV(i))));
        r=d.a;
        assert(d.job==job && r.status==a.status(i) && r.passed==a.converged(i) && r.updates==a.updates(i) && r.calls==a.iterations(i));
        assert(norm(r.U-r.us(:,end),inf)==0 || ~r.passed);
        r.n=r.ns(:,end); r.ok=r.passed; r.endpoint=d.endpoint; r.seconds=d.ms/1000;
        r.TMM=r.calls*(job=="TMM"); r.NN=r.calls-r.TMM;
        Z=fill(Z,i,r);
        Z.neg(i)=d.neg;
    end
    S.(name)=Z;
end
stages=["core","variants"]; if smoke, stages="smoke"; end
for stage=stages
    path=fullfile(p.data,'mixed',stage);
    if ~isfile(fullfile(path,'plan.csv'))
        waiting(end+1,1)="suite/"+stage; continue
    end
    spec=readtable(fullfile(path,'plan.csv'),'TextType','string');
    if isfile(fullfile(path,'pass.mat'))
        pass=load(fullfile(path,'pass.mat'));
        assert(isequal(pass.spec,spec{:,:}) && pass.count==n && pass.stage==stage);
    else
        waiting(end+1,1)="pass/"+stage;
    end
    for j=1:height(spec)
        job=spec.model(j); rule=spec.rule(j); method=spec.route(j);
        name=join(spec{j,:},"__"); dir1=fullfile(path,name);
        file=fullfile(dir1,'attempts.csv');
        if ~isfile(file), waiting(end+1,1)=name; continue; end
        a=readtable(file,'TextType','string');
        if height(a)~=n, waiting(end+1,1)=name; continue; end
        assert(all(a.job==job & a.rule==rule & a.method==method));
        Z=base(a.curve,a.mV,job,rule,method);
        isfixed=rule=="aa_aitken" && method=="pure" && ismember(job,["FNO_50","C_50"]);
        if isfixed
            B=readtable(fullfile(dir1,'fixed.csv'),'TextType','string');
            assert(height(B)==4*n && all(B.job==job));
            B.Urel=nan(height(B),1); B.Jrel=B.Urel; B.reference_ok=false(height(B),1);
            ref=S.TMM__aa_aitken__tmm;
        end
        for i=1:n
            d=load(fullfile(dir1,sprintf('c%d_b%03d.mat',a.curve(i),a.mV(i))));
            r=d.a;
            assert(d.job==job && r.rule==rule && r.route==method && a.status(i)==r.status && r.ok==a.ok(i));
            assert(r.TMM==a.TMM(i) && r.NN==a.NN(i) && r.updates==a.updates(i));
            assert(abs(r.seconds-a.solve_s(i))<1e-9 && (~r.ok || isequal(r.states(:,end),r.U)));
            Z=fill(Z,i,r);
            assert(a.current_ok(i)==Z.current_ok(i) && anyclose(a.J(i),Z.J(i)));
            Z.fallback(i)=r.fallback; Z.warm(i)=r.warm_steps;
            if isfixed
                assert(numel(d.fixed)==4);
                for k=0:3
                    b=d.fixed{k+1}; ix=4*(i-1)+k+1;
                    assert(b.K==k && B.K(ix)==k && B.mV(ix)==Z.mV(i) && B.curve(ix)==Z.curve(i));
                    assert(b.status==B.status(ix) && b.strict==B.strict(ix) && b.steps==B.steps(ix));
                    assert(b.cert_calls==B.cert_calls(ix) && anyclose(b.r,B.residual(ix)) && anyclose(b.net,B.net(ix)));
                    if b.status=="fixed_budget"
                        assert(r.ok && b.steps==k && b.cert_calls==1 && b.strict==(b.r<1e-6 && abs(b.net)<1e-5));
                        if k==0, assert(isequal(b.U,r.U)); end
                        assert(isequal(b.U-b.U(1),b.endpoint.v) && anyclose(b.endpoint.J,B.J(ix)));
                        if ref.ok(i)
                            B.reference_ok(ix)=true;
                            B.Urel(ix)=norm(b.endpoint.v.'-ref.v(i,:))/norm(ref.v(i,:));
                            if ref.mV(i)>0 && ref.current_ok(i) && b.endpoint.current_ok
                                B.Jrel(ix)=abs(b.endpoint.J/ref.J(i)-1);
                            end
                        end
                    end
                end
            end
        end
        if isfixed, fixed=[fixed;B]; end %#ok<AGROW>
        assert(~isfield(S,name));
        S.(name)=Z;
    end
end
if strict
    assert(isempty(waiting) && numel(fieldnames(S))==67 && height(offline)==18);
    assert(height(fixed)==2*4*144);
end
A=table; M=table; peaks=table;
for key=string(fieldnames(S))'
    Z=S.(key); rule=Z.rule(1);
    R=S.("TMM__"+rule+"__tmm");
    assert(isequal(Z.curve,R.curve) && isequal(Z.mV,R.mV));
    pair=Z.ok & R.ok;
    curr=pair & Z.mV>0 & Z.current_ok & R.current_ok;
    Z.pair=pair; Z.Urel=nan(n,1); Z.Jrel=Z.Urel; Z.nrel=Z.Urel; Z.left_gap_eV=Z.Urel;
    Z.Urel(pair)=vecnorm(Z.v(pair,:)-R.v(pair,:),2,2)./vecnorm(R.v(pair,:),2,2);
    Z.nrel(pair)=vecnorm(Z.n(pair,:)-R.n(pair,:),2,2)./vecnorm(R.n(pair,:),2,2);
    Z.left_gap_eV(pair)=abs(Z.left(pair)-R.left(pair))/1.60218;
    Z.Jrel(curr)=abs(Z.J(curr)./R.J(curr)-1);
    Z.ref_s=R.s;
    assert(all(isfinite(Z.Urel(pair)+Z.nrel(pair))) && all(isfinite(Z.Jrel(curr))));
    Z=removevars(Z,{'v','n'});
    A=[A;Z]; %#ok<AGROW>
    M=[M;aggregate(Z,pair,"per_strategy")]; %#ok<AGROW>
    if ~smoke && ismember(Z.method(1),["pure","tmm"]) && ismember(rule,["half","aa_aitken"])
        for c=0:3
            Q=Z(Z.curve==c,:); W=R(R.curve==c,:);
            P=peak(Q); F=peak(W);
            P.delta_mV=P.peak_mV-F.peak_mV;
            P.delta_valley_mV=P.valley_mV-F.valley_mV;
            P.delta_J=P.peak_J/F.peak_J-1;
            P.delta_PVCR=P.PVCR/F.PVCR-1;
            peaks=[peaks;P]; %#ok<AGROW>
        end
    end
end
% Each seed is compared to its own baseline, over exactly the same cases.
for rule=["half","aa_aitken"]
    for seed=["50","1","2"]
        X=A(A.job=="FNO_"+seed & A.rule==rule & A.method=="pure",:);
        if isempty(X), continue; end
        for variant=["C","A","B","AC"]
            Y=A(A.job==variant+"_"+seed & A.rule==rule & A.method=="pure",:);
            if isempty(Y), continue; end
            pair=X.pair & Y.pair;
            ii=pair & isfinite(X.Jrel) & isfinite(Y.Jrel);
            X1=X; X1.Jrel(~ii)=NaN; Y.Jrel(~ii)=NaN;
            grp="FNO_vs_"+variant+"_"+seed;
            M=[M;aggregate(X1,pair,grp);aggregate(Y,pair,grp)]; %#ok<AGROW>
        end
    end
end
if ~isempty(offline), writetable(offline,fullfile(out,'offline.csv')); end
if ~isempty(peaks), writetable(peaks,fullfile(out,'peaks.csv')); end
writetable(A,fullfile(out,'benchmarks.csv'));
writetable(M,fullfile(out,'metrics.csv'));
if ~isempty(fixed)
    F=table;
    for job=unique(fixed.job)'
        for k=0:3
            Q=fixed(fixed.job==job & fixed.K==k,:);
            p1=Q.reference_ok;
            F=[F;table(job,k,height(Q),nnz(p1),nnz(Q.strict),nnz(isfinite(Q.Jrel)),...
                mean(Q.Urel,'omitnan'),median(Q.Urel,'omitnan'),mean(Q.Jrel,'omitnan'),...
                median(Q.residual(p1)),sum(Q.correction_s(p1)),sum(Q.cert_s(p1)),...
                'VariableNames',{'job','K','attempts','pairs','certified','J_pairs','U_mean','U_median',...
                'J_mean','residual_median','correction_s','cert_s'})]; %#ok<AGROW>
        end
    end
    writetable(fixed,fullfile(out,'fixed_attempts.csv'));
    writetable(F,fullfile(out,'fixed_metrics.csv'));
end
if ~isempty(waiting), writelines(waiting,fullfile(out,'pending.txt')); end
save16(char(fullfile(out,'report.mat')),struct('mode',mode,'pending',waiting,'metrics',M,'time',datetime('now')));
disp(M(M.population=="per_strategy",["job","rule","method","passed","pairs","U_mean","J_mean","updates","TMM","NN"]));
end

function Z=base(c,b,job,rule,method)
n=numel(c);
assert(isequal(c(:),floor((0:n-1)'/36)) && isequal(b(:),mod((0:n-1)',36)*10));
Z=table(repmat(job,n,1),repmat(rule,n,1),repmat(method,n,1),c,b,'VariableNames',{'job','rule','method','curve','mV'});
Z.status=strings(n,1); Z.ok=false(n,1); Z.current_ok=false(n,1); Z.fallback=false(n,1);
for k=["r","net","updates","TMM","NN","s","J","left","neg","warm"], Z.(k)=nan(n,1); end
Z.v=nan(n,136); Z.n=Z.v;
end

function Z=fill(Z,i,r)
assert(r.V==Z.mV(i)/1000 && r.updates<=201 && r.ok==(r.status=="pass"));
if Z.method(i)=="pure", assert(r.TMM==0); end
if Z.job(i)=="TMM", assert(r.NN==0); end
Z.status(i)=r.status; Z.ok(i)=r.ok; Z.s(i)=r.seconds; Z.updates(i)=r.updates;
Z.net(i)=r.net; Z.r(i)=r.r; Z.TMM(i)=r.TMM; Z.NN(i)=r.NN;
if ~r.ok, return; end
assert(r.r<1e-6 && abs(r.net)<1e-5 && isequal(r.U-r.U(1),r.endpoint.v));
if Z.method(i)~="pure", assert(r.audit<1e-6 && abs(r.auditNet)<1e-5); end
Z.v(i,:)=r.endpoint.v.'; Z.n(i,:)=r.n.'; Z.left(i)=r.U(1);
Z.J(i)=r.endpoint.J; Z.current_ok(i)=r.endpoint.current_ok;
end

function x=anyclose(a,b)
x=(isnan(a) && isnan(b)) || abs(a-b)<1e-12*max(1,abs(b));
end

function T=aggregate(z,ix,pop)
a=z(ix,:); w=z.status=="budget";
ratio=NaN; if any(ix), ratio=sum(a.ref_s)/sum(a.s); end
T=table(z.job(1),z.rule(1),z.method(1),pop,height(z),nnz(z.ok),height(a),nnz(isfinite(a.Jrel)),...
    mean(a.Urel),median(a.Urel),mean(a.Jrel,'omitnan'),mean(a.nrel),mean(a.updates),sum(a.TMM),sum(a.NN),...
    sum(a.s),sum(a.ref_s),ratio,sum(z.s),sum(z.ref_s)/sum(z.s),nnz(z.fallback),nnz(w),...
    nnz(w & z.r<1e-6 & abs(z.net)>=1e-5),nnz(z.status=="invalid_density"),nnz(z.status=="out_of_domain"),...
    nnz(z.status=="audit_failed"),nnz(a.neg>0),nnz(isfinite(a.neg)),...
    'VariableNames',{'job','rule','method','population','attempts','passed','pairs','J_pairs','U_mean','U_median',...
    'J_mean','n_mean','updates','TMM','NN','paired_s','paired_ref_s','paired_ratio_concurrent','all_s',...
    'all_ratio_concurrent','fallbacks','budget','charge_only_at_limit','invalid_n','invalid_U','audit_failed',...
    'negative_ends','checked_ends'});
end

function P=peak(Q)
% Match the manuscript's sampled-maximum definition. Expose gaps separately.
good=Q.ok & Q.current_ok & Q.mV>0;
pp=NaN; vp=NaN; vv=NaN; vj=NaN; valid=false;
ix=find(good);
if ~isempty(ix)
    [pp,x]=max(Q.J(ix)); u=ix(x); vp=Q.mV(u);
    after=ix(x:end); [vj,y]=min(Q.J(after)); v=after(y); vv=Q.mV(v);
    valid=u>2 && v>u && v<height(Q) && all(good([u-1,u+1,v-1,v+1]));
end
P=table(Q.job(1),Q.rule(1),Q.curve(1),nnz(good),vp,pp,vv,vj,pp/vj,valid,all(good(2:end)),...
    'VariableNames',{'job','rule','curve','points','peak_mV','peak_J','valley_mV','valley_J','PVCR','interior_bracketed','complete_positive'});
end
