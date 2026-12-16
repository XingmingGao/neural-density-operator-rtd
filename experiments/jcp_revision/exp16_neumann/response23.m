function response23(kind,smoke)
% Keep the nominal diagnostics; isolate sensitivity to Dn by holding both
% endpoint residuals and density values fixed as only the Jacobian changes.
if nargin<2, smoke=false; end
p=config17; kind=string(kind); assert(ismember(kind,["ood","half","aa"]));
root=fullfile(p.root,'run06');
f=load(fullfile(root,'response',kind,'complete.mat'));
e=load(fullfile(root,'endpoints',kind,'complete.mat'));
w=load(fullfile(root,'refine',kind,'complete.mat'));
assert(f.kind==kind && e.kind==kind && w.kind==kind);
T=e.metrics; F=f.metrics;
assert(height(T)==numel(e.jobs)*height(F));
assert(isequal(F(:,["curve","mV"]),f.plan(:,["curve","mV"])));
T.role=repmat(f.plan.role,numel(e.jobs),1);
T.stratum=repmat("benchmark",height(T),1);
if kind=="ood"
    T.stratum(T.curve<4 & T.mV<=400)="extended_bias";
    T.stratum(T.curve<4 & T.mV>400)="high_bias";
    T.stratum(T.curve==4)="low_Ef"; T.stratum(T.curve==5)="high_Ef";
end
T.h=repmat(1e-5,height(T),1); T.ref_rho=repmat(F.rho,numel(e.jobs),1);
T.ref_init_slow=repmat(F.init_slow,numel(e.jobs),1);
T.ref_slow_dim=repmat(F.slow_dim,numel(e.jobs),1);
T.norm_ratio=T.predicted_norm./T.observed_norm;
assert(all(isfinite(T.fixed_gap)==(T.TMM_ok & T.NN_ok)));
for job=e.jobs
    a=T(T.job==job,:);
    assert(isequal(a(:,["curve","mV"]),F(:,["curve","mV"])) && isequal(a.TMM_ok,F.ok));
    assert(isequal(a(a.sensitive,["curve","mV"]),w.sites));
end
if smoke
    assert(kind=="ood");
    T=T(T.sensitive,:); assert(height(T)==6);
else
    check=load(fullfile(root,'analysis','trial','pass.mat'));
    assert(isequal(check.text,fileread(which('response23'))));
end
% Use all three comparison steps for every flagged site. The last step is
% a sensitivity report, not a replacement for the originally computed rows.
Q=T; W=table;
for ii=find(T.sensitive)'
    t=T(ii,:); c=t.curve; b=t.mV; V=b/1000;
    f0=sprintf('c%d_b%03d',c,b);
    g=load(fullfile(root,'response',kind,[f0 '.mat']));
    v=load(fullfile(root,'endpoints',kind,t.job,[f0 '.mat']));
    assert(isequal(v.ref,g.U) && g.row.ok && g.source==kind);
    d=rtd_device(g.ef); z=v.z;
    for power=5:8
        sources="frozen";
        special=kind=="ood" && c==0 && ismember(b,[380,410,450]);
        if special && power>5, sources=[sources,"adaptive"]; end
        for source=sources
            h=10^-power;
            if power==5
                x=g.z;
            else
                fn=sprintf('%s_h%d.mat',f0,power);
                path=fullfile(root,'refine',kind,fn);
                if special, path=fullfile(root,'refine','trial',fn); end
                if source=="adaptive", path=fullfile(root,'adaptive',fn); end
                snap=load(path);
                assert(snap.h==h && isequal(snap.z.U,g.U));
                x=snap.z;
            end
            assert(rcond(x.J)>eps && x.proj_defect<1e-7);
            r=t; r.h=h;
            r.ref_D_rel=norm(z.Dr-x.D,2)/norm(x.D,2);
            r.ref_rho=x.rho; r.ref_slow_dim=x.slow_dim;
            init=g.start-g.U; r.ref_init_slow=norm(x.P*init)/norm(init);
            if t.NN_ok
                assert(isequal(z.e,v.U-g.U) && t.TMM_ok);
                a=z.e; av=a-a(1);
                rhs=z.hat.R-g.z.R;
                assert(norm(rhs-d.q^2*(z.hat.n-z.fresh)-z.rhs_adaptive,inf)<1e-10);
                assert(norm(rhs-d.q^2*(z.hat.n-z.frozen)-z.rhs_fixed,inf)<1e-10);
                pf=x.J\z.rhs_fixed; pa=x.J\z.rhs_adaptive;
                p0=x.J\(z.rhs_adaptive+g.z.R); pav=pa-pa(1);
                r.fixed_gap=norm(pf-a)/norm(a); r.adaptive_gap=norm(pa-a)/norm(a);
                r.shape_fixed_gap=norm(pf-pf(1)-av)/norm(av);
                r.shape_adaptive_gap=norm(pav-av)/norm(av);
                r.drop_reference_gap=norm(p0-a)/norm(a);
                r.predicted_norm=norm(pa); r.norm_ratio=norm(pa)/norm(a);
                r.cosine=(pa'*a)/(norm(pa)*norm(a));
                r.shape_cosine=(pav'*av)/(norm(pav)*norm(av));
                r.slow=norm(x.P*a)/norm(a);
                if power==5
                    assert(norm(t{1,["fixed_gap","adaptive_gap","ref_D_rel","slow","cosine"]}-...
                        r{1,["fixed_gap","adaptive_gap","ref_D_rel","slow","cosine"]},inf)<1e-9);
                end
            end
            if power==8 && source=="frozen", Q(ii,:)=r; end
            r.D_source=source; r.condJ=x.condJ;
            W=[W;r]; %#ok<AGROW>
        end
    end
end
if smoke, part="trial"; else, part=kind; end
dest=fullfile(root,'analysis',part); if ~isfolder(dest), mkdir(dest); end
result=fullfile(dest,string(datetime('now','Format','yyyyMMdd_HHmmss_SSS')));
mkdir(result);
if ~isempty(W), writetable(W,fullfile(result,'sensitivity.csv')); end
writetable(T,fullfile(result,'primary.csv')); writetable(Q,fullfile(result,'checked.csv'));
summary=table;
for view=["primary","checked"]
    A=T; if view=="checked", A=Q; end
    for job=e.jobs
        B=A(A.job==job,:);
        for group=["all",unique(B.stratum,'stable')']
            if group=="benchmark", continue; end
            t=B; if group~="all", t=t(t.stratum==group,:); end
            ok=t.TMM_ok; pair=ok & t.NN_ok;
            y=t(pair,:); M=height(y);
            r=table(view,job,group,height(t),nnz(ok),nnz(t.NN_ok),M,nnz(y.sensitive),...
                nnz(y.end_raw_neg>0),nnz(y.end_raw_zero>0),nnz(y.rho_hat>=1),nnz(y.cosine<0),...
                nnz(y.shape_cosine<0),nnz(y.adaptive_gap>1),nnz(y.shape_adaptive_gap>1),...
                'VariableNames',{'view','job','group','sites','references','stopped','pairs','sensitive_pairs',...
                'negative','kink','rho_ge1','opposite','shape_opposite','gap_gt1','shape_gap_gt1'});
            r.D_all=median(t.ref_D_rel(ok)); r.D_paired=median(y.ref_D_rel);
            for field=["ref_rho","ref_init_slow","ref_n_rel","same_state_n_rel","rho_hat",...
                    "rho_hat_stopped","slow","U_rel","fixed_gap","adaptive_gap","shape_fixed_gap",...
                    "shape_adaptive_gap","drop_reference_gap","cosine","shape_cosine","norm_ratio"]
                r.(field)=median(y.(field),'omitnan');
            end
            r.max_gap=NaN; r.min_cos=NaN; r.max_shape_gap=NaN;
            if M>0
                r.max_gap=max(y.adaptive_gap); r.min_cos=min(y.cosine);
                r.max_shape_gap=max(y.shape_adaptive_gap);
                assert(all(abs(y.adaptive_gap.^2-(1+y.norm_ratio.^2-2*y.norm_ratio.*y.cosine))...
                    <1e-9*max(1,y.adaptive_gap.^2)));
            end
            summary=[summary;r]; %#ok<AGROW>
        end
    end
end
writetable(summary,fullfile(result,'summary.csv'));
save16(char(fullfile(result,'analysis.mat')),struct('text',fileread(which('response23')),...
    'kind',kind,'summary',summary,'smoke',smoke,'time',datetime('now')));
if smoke, save16(char(fullfile(dest,'pass.mat')),struct('text',fileread(which('response23')))); end
disp(summary(summary.group=="all",["view","job","pairs","D_all","rho_hat","fixed_gap","adaptive_gap","min_cos"]));
fprintf('RESPONSE_CHECKED %s smoke=%d %s\n',kind,smoke,result);
end
