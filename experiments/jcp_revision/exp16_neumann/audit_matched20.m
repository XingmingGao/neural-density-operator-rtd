function out=audit_matched20
% Two sets: failed direct solves, and converged solutions on another path.
p=config17; root=fullfile(p.root,'run03','matched','full');
s=load(fullfile(root,'pass.mat'));
T=readtable(fullfile(root,'matched.csv'),'TextType','string');
assert(~s.smoke && height(T)==70 && height(unique(T(:,1:3),'rows'))==70);
assert(numel(s.jobs)==7 && size(s.points,1)==10);
T.tmm_r4=nan(height(T),1); T.tmm_q4=T.tmm_r4; T.final_J=T.tmm_r4;
T.final_ratio=T.tmm_r4; T.u_inf_eV=T.tmm_r4; T.direct_ratio=T.tmm_r4;
for i=1:height(T)
    t=T(i,:); c=t.curve; b=t.mV; job=t.job;
    f=load(fullfile(root,job+sprintf('_c%d_b%03d.mat',c,b)));
    direct=load(fullfile(p.root,'run03','ood','full','TMM',"c"+c,sprintf('ood_b%03d.mat',b)));
    ref=load(fullfile(p.original,'corrected',"c"+c,sprintf('b%03d.mat',b)));
    a=f.a; g=direct.a;
    assert(isequal(a.start,g.start) && isequal(f.ref,ref.e) && ref.ok);
    assert(g.status==t.direct_status && a.status==t.status && a.V==b/1000 && a.rule=="aa_aitken");
    assert(t.previous_mV==g.from && a.updates==t.updates && a.TMM==t.TMM && a.NN==t.NN);
    assert(ismember(job,s.jobs) && ismember([c b],s.points,'rows'));
    assert(t.TMM_check==(t.TMM_residual_V<1e-6 && abs(t.TMM_net)<1e-5));
    if g.ok
        T.direct_ratio(i)=g.endpoint.J/ref.e.J;
        assert(g.endpoint.current_ok && T.direct_ratio(i)>10);
    end
    if a.ok
        assert(a.r<1e-6 && abs(a.net)<1e-5);
        assert(isequal(a.endpoint.v,a.U-a.U(1)));
        assert(abs(norm(a.endpoint.v-ref.e.v)/norm(ref.e.v)-t.U_rel)<1e-10);
        T.u_inf_eV(i)=norm(a.endpoint.v-ref.e.v,inf)/1.60218;
        if a.endpoint.current_ok
            assert(abs(abs(a.endpoint.J/ref.e.J-1)-t.J_rel)<1e-9);
        end
    end
    if job=="TMM"
        if a.ok
            T.tmm_r4(i)=a.recheck.r4; T.tmm_q4(i)=a.recheck.q4;
            assert(abs(norm(f.n3-a.recheck.n4)/norm(a.recheck.n4)-t.TMM_quadrature_difference)<1e-14);
        end
        continue
    end
    if ~a.ok, assert(isempty(f.finish)); continue; end
    assert(f.finish.status==t.finish_status && f.finish.TMM==t.finish_calls && isequal(f.finish.start,a.U));
    if f.finish.ok
        assert(f.finish.audit<1e-6 && abs(f.finish.auditNet)<1e-5);
        if f.finish.endpoint.current_ok
            T.final_J(i)=f.finish.endpoint.J;
            T.final_ratio(i)=T.final_J(i)/ref.e.J;
            assert(abs(abs(T.final_ratio(i)-1)-t.after_J_rel)<1e-9);
        end
    end
end
direct=T(T.job=="TMM" & T.status=="pass",:);
disp(direct(:,["mV","direct_ratio","TMM_quadrature_difference","tmm_r4","tmm_q4"]));
M=table;
for stratum=["budget","pass"]
    for arch=["FNO","C"]
        Q=T(T.direct_status==stratum & startsWith(T.job,arch+"_"),:);
        assert(height(Q)==15);
        U=Q.U_rel(isfinite(Q.U_rel)); J=Q.J_rel(isfinite(Q.J_rel));
        k=nnz(Q.status=="pass"); h=nnz(Q.finish_status=="pass");
        rec=table(stratum,arch,height(Q),k,nnz(Q.TMM_check),h,nnz(Q.final_ratio>10),...
            nnz(isfinite(Q.final_ratio)),numel(U),median(U),max(U),numel(J),median(J),max(J),...
            median(Q.updates),median(Q.finish_calls,'omitnan'),...
            'VariableNames',{'direct','arch','attempts','passed','cert','finish','high_after','valid_after',...
            'U_count','median_U','max_U','J_count','median_J','max_J','updates','finish_calls'});
        M=[M;rec]; %#ok<AGROW>
    end
end
disp(M);
out=fullfile(root,"checks_"+string(datetime('now','Format','yyyyMMdd_HHmmss_SSS')));
assert(~isfolder(out)); mkdir(out);
writetable(T,fullfile(out,'verified.csv')); writetable(M,fullfile(out,'strata.csv')); disp(out);
end
