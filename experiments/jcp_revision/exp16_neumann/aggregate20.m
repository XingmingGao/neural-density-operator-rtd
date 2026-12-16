function aggregate20(job,smoke)
% Evaluate a fixed pool of visits, not the visits of each fine-tuned model.
% The initial weights use their own saved main scans with no new continuation.
if nargin<2, smoke=false; end
job=string(job); assert(ismember(job,["FNO_50","MLP_49"]));
p=config17; main=p.original; root=fullfile(p.root,'run05');
if job=="MLP_49", main=p.data; end
part="models"; if smoke, part="tests"; end
out=fullfile(root,'evaluation',part,job); if ~isfolder(out), mkdir(out); end
s=load(fullfile(p.original,'dataset.mat'),'st','id','group','X','n','step');
pool=fullfile(root,'collect','full',job);
g=load(fullfile(pool,'pass.mat')); visits=load(fullfile(pool,'labels.mat'));
assert(~g.smoke && g.job==job && g.labels==numel(visits.id) && isequal(visits.st,s.st));
assert(all(ismember(visits.id,s.id(s.group==1))) && ~any(ismember(visits.id,s.id(s.group~=1))));
meta=jsondecode(fileread(fullfile(main,'models',job,'done.json')));
assert(meta.epochs==1500 && strcmp(meta.weights,g.weights) && strcmp(meta.weights,visits.weights));
p.data=out;
if ~smoke
    test=load(fullfile(root,'evaluation','tests',job,'pass.mat'));
    assert(test.smoke && isequal(test.text,fileread(which('aggregate20'))));
    freeze16(p,"eval",["aggregate20","solve_path16","schedule16","endpoint16","call16","features16",...
        "transport_frame","iterate16","rtd_step","rtd_current","rtd_wave","rtd_device","linear21",...
        "network_jac21","network16","network17","config16","config17"]);
end
base=network17(job,false);
mod=py.importlib.import_module('nn20');
assert(strcmpi(char(py.str(mod.ROOT)),root));
arms=["initial","control","augmented","weighted","near"];
if job=="MLP_49", arms=[arms(1:3),"converged"]; end
ix=find(s.group==3); jx=(1:g.labels)';
ref=readtable(fullfile(p.original,'paths','TMM_coarse.csv'),'TextType','string');
ref=ref(ref.stratum=="baseline",:);
assert(height(ref)==144 && all(ref.converged));
curves=1:4; sub="coarse";
if smoke
    ix=ix(1:3); jx=jx(1:3); ref=ref(1:3,:); curves=1; sub="trial";
end
for j=curves, p.bias{j}=0:10:350; end
allrows=table; scores=table;
for arm=arms
    name=job+"_"+arm;
    dest=fullfile(out,arm); if ~isfolder(dest), mkdir(dest); end
    if arm=="initial"
        model=base; digest=meta.weights;
        extra=0; draws=0; steps=0; selected=0;
    else
        manifest=fullfile(root,part,job,arm,'done.json');
        m=jsondecode(fileread(manifest));
        model=mod.Predictor(char(job),char(arm),logical(smoke));
        assert(strcmp(m.key.parent,g.weights) && m.key.smoke==smoke);
        digest=m.(m.key.rule); extra=m.labels; draws=m.added_draws; steps=m.steps;
        selected=steps; if job=="MLP_49", selected=m.best_step; end
        if ~smoke && job=="FNO_50"
            assert(steps==11250 && m.key.batch==128);
            if arm=="augmented"
                assert(extra==g.labels && draws==floor(steps*128*extra/(nnz(s.group==1)+extra)));
            elseif arm=="weighted" || arm=="near"
                assert(draws==16*steps && extra==g.labels*(arm=="weighted")+g.near*(arm=="near"));
            else
                assert(draws==0 && extra==0);
            end
        elseif ~smoke
            assert(steps==300*ceil((nnz(s.group==1)+extra)/128));
            assert(extra==g.labels*(arm=="augmented")+g.passed*(arm=="converged"));
        end
    end
    key=struct('job',job,'arm',arm,'smoke',smoke,'weights',digest,'nlabels',g.labels,...
        'inference',fileread(fullfile(p.root,'nn20.py')),'deriv',fileread(fullfile(p.root,'nn21.py')));
    signature=char(fullfile(dest,'manifest.mat'));
    if isfile(signature), assert(isequaln(load(signature),key)); else, save16(signature,key); end
    t=offline(model,s,ix,smoke); v=offline(model,visits,jx,smoke);
    v.near=visits.near(jx); v.passed=visits.passed(jx);
    writetable(t,fullfile(dest,'test.csv')); writetable(v,fullfile(dest,'visits.csv'));
    scores=[scores;table(arm,extra,draws,steps,selected,height(t),mean(t.n_rel),mean(t.Q_rel),...
        height(v),mean(v.n_rel),mean(v.Q_rel),mean(v.n_rel(v.near)),mean(v.n_rel(v.passed)),...
        'VariableNames',{'arm','labels','draws','steps','selected_step','test_states','test_n','test_Q',...
        'visit_states','visit_n','visit_Q','late_n','successful_visit_n'})]; %#ok<AGROW>
    if arm=="initial"
        r=readtable(fullfile(main,'paths',job+"_coarse.csv"),'TextType','string');
        r=r(r.stratum=="baseline",:); r=r(1:height(ref),:);
        source=fullfile(main,'paths','coarse',job);
        assert(all(r.job==job)); r.job(:)=name;
        for col=["converged","current_ok","flag_shift"], r.(col)=logical(r.(col)); end
    else
        r=table;
        for j=curves, r=[r;solve_path16(p,j,false,name,model,s.st,smoke)]; end %#ok<AGROW>
        source=fullfile(out,'paths',sub,name);
    end
    assert(isequal(r(:,["curve","mV"]),ref(:,["curve","mV"])));
    r.arm=repmat(arm,height(r),1);
    r.paired=r.converged & ref.converged;
    for col=["ref_n","ref_D","U_rel","left_eV_err","n_rel","J_rel","rho_hat","rho_at_stop"]
        r.(col)=nan(height(r),1);
    end
    for i=1:height(r)
        c=r.curve(i); b=r.mV(i);
        if i==1 || r.curve(i-1)~=c, d=rtd_device(p.ef(c+1)); end
        file=fullfile("c"+c,sprintf('b%03d.mat',b));
        w=load(fullfile(source,file)); x=w.a;
        refdata=load(fullfile(p.root,'run06','response','half',sprintf('c%d_b%03d.mat',c,b)));
        assert(refdata.row.ok && refdata.ef==d.E_f && w.ef==d.E_f && x.V==b/1000);
        assert(x.passed==r.converged(i) && x.updates==r.updates(i) && x.status==r.status(i));
        a=refdata.z;
        [n,D]=network_jac21(model,d,a.U,x.V,s.st);
        r.ref_n(i)=norm(n-a.n)/norm(a.n);
        r.ref_D(i)=norm(D-a.D,2)/norm(a.D,2);
        if ~r.paired(i), continue; end
        [n,D]=network_jac21(model,d,x.U,x.V,s.st);
        assert(norm(n-x.ns(:,end))<1e-6*norm(n));
        h=linear21(d,x.U,n,D);
        assert(h.r<1e-6 && abs(h.net)<1e-5);
        r.rho_hat(i)=h.rho; r.rho_at_stop(i)=h.rho_stopped;
        v0=a.U-a.U(1); assert(w.endpoint.v(1)==0);
        r.U_rel(i)=norm(w.endpoint.v-v0)/norm(v0);
        r.left_eV_err(i)=abs(x.U(1)-a.U(1))/d.ev;
        r.n_rel(i)=norm(n-a.n)/norm(a.n);
        if b>0 && r.current_ok(i) && ref.current_ok(i)
            r.J_rel(i)=abs(w.endpoint.J/ref.J(i)-1);
        end
    end
    writetable(r,fullfile(dest,'bench.csv'));
    allrows=[allrows;r]; %#ok<AGROW>
    fprintf('%s %s: test %.5g visits %.5g paired %d/%d\n',job,arm,mean(t.n_rel),mean(v.n_rel),nnz(r.paired),height(r));
end
assert(height(allrows)==height(ref)*numel(arms));
paired=all(reshape(allrows.paired,height(ref),[]),2);
usable=all(reshape(isfinite(allrows.J_rel),height(ref),[]),2);
assert(all(usable<=paired)); summary=table;
for arm=arms
    r=allrows(allrows.arm==arm,:);
    for set=["own","common"]
        q=r.paired; current=isfinite(r.J_rel);
        if set=="common", q=paired; current=usable; end
        row=table(arm,set,nnz(r.converged),nnz(q),nnz(current),mean(r.ref_n),median(r.ref_D),...
            mean(r.U_rel(q)),median(r.U_rel(q)),mean(r.n_rel(q)),mean(r.J_rel(current)),...
            mean(r.updates(q)),median(r.rho_hat(q)),median(r.rho_at_stop(q)),...
            'VariableNames',{'arm','set','passed','pairs','J_pairs','ref_n_mean','ref_D_median',...
            'U_mean','U_median','n_mean','J_mean','updates','rho_median','rho_at_stop_median'});
        summary=[summary;row]; %#ok<AGROW>
    end
end
writetable(scores,fullfile(out,'offline.csv')); writetable(summary,fullfile(out,'summary.csv'));
writetable(allrows,fullfile(out,'bench.csv'));
save16(char(fullfile(out,'pass.mat')),struct('job',job,'smoke',smoke,'summary',summary,...
    'scores',scores,'time',datetime('now'),'text',fileread(which('aggregate20'))));
fprintf('AGGREGATION_EVALUATED %s smoke=%d\n',job,smoke);
end

function t=offline(model,s,ix,smoke)
pred=nan(numel(ix),136);
for a=1:128:numel(ix)
    j=a:min(a+127,numel(ix));
    pred(j,:)=call16(model,s.X(ix(j),:,:),s.st);
end
assert(all(isfinite(pred) & pred>=0,'all'));
if smoke
    for k=1:numel(ix)
        y=call16(model,s.X(ix(k),:,:),s.st);
        assert(norm(y-pred(k,:))<1e-4*max(norm(y),1e-10));
    end
end
w=ones(136,1); w([1 end])=.5;
d=pred-s.n(ix,:);
t=table(ix,s.id(ix),s.step(ix),vecnorm(d,2,2)./vecnorm(s.n(ix,:),2,2),...
    abs(d*w)./(s.n(ix,:)*w),'VariableNames',{'state','case_id','step','n_rel','Q_rel'});
end
