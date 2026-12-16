function out=cohorts25(report,mode)
% A row on a common population always uses the same condition IDs for
% every included model and seed; the current subset is intersected separately.
p=config17; report=string(report); mode=string(mode);
assert(ismember(mode,["trial","main","derivatives"]));
trial=mode=="trial"; deriv=mode=="derivatives";
proof=load(fullfile(report,'report.mat'));
assert(proof.mode=="final" && isempty(proof.pending));
A=readtable(fullfile(report,'benchmarks.csv'),'TextType','string');
O=readtable(fullfile(report,'offline.csv'),'TextType','string');
assert(height(A)==67*144 && height(O)==18 && all(O.epochs==1500) && all(O.states==2376));
root=fullfile(p.root,'run03','cohorts');
if ~isfolder(root), mkdir(root); end
if ~trial
    passed=load(fullfile(root,'trial.mat'));
    assert(isequal(passed.text,fileread(which('cohorts25'))) && passed.report==report);
end
out=fullfile(root,mode+"_"+string(datetime('now','Format','yyyyMMdd_HHmmss_SSS')));
mkdir(out);
seed=[50 1 2]; J=["FNO","A","B","C","AC"];
n=144; if trial, n=3; end
rows=table; ids=table; summary=table; contrasts=table;
for rule=["half","aa_aitken"]
    z=A(A.rule==rule & A.method=="pure",:);
    if deriv
        kind="half"; if rule=="aa_aitken", kind="aa"; end
        x=load(fullfile(p.root,'run06','endpoints',kind,'complete.mat'));
        assert(x.kind==kind && height(x.metrics)==18*144);
    end
    I=true(n,15); current=I; data=cell(5,3);
    for j=1:5
        for k=1:3
            job=J(j)+"_"+seed(k); a=z(z.job==job,:);
            assert(height(a)==144 && isequal(a.curve*36+a.mV/10,(0:143)'));
            if deriv
                q=x.metrics(x.metrics.job==job,:);
                assert(isequal(q.curve,a.curve) && isequal(q.mV,a.mV) && all(q.NN_ok==a.ok));
                good=logical(a.pair);
                assert(all(q.TMM_ok) && all(isfinite(q.ref_D_rel)) && all(isfinite(q.end_raw_neg(good))));
                assert(all(abs(q.U_rel(good)-a.Urel(good))<1e-9));
                if rule=="half", assert(all(a.neg(good)==q.end_raw_neg(good))); end
                a.neg=q.end_raw_neg; a.D=q.ref_D_rel; a.rho=q.rho_hat;
            else
                a.D=nan(144,1); a.rho=a.D;
            end
            a=a(1:n,:); data{j,k}=a;
            col=j+5*(k-1);
            I(:,col)=logical(a.pair); current(:,col)=isfinite(a.Jrel);
            assert(all(current(:,col)<=I(:,col)));
        end
    end
    for group=["FNO_C","FNO_C_AC","all_variants"]
        choices=[1 4];
        if group=="FNO_C_AC", choices=[1 4 5]; elseif group=="all_variants", choices=1:5; end
        cols=reshape(choices(:)+5*(0:2),[],1);
        common=all(I(:,cols),2); cur=all(current(:,cols),2);
        template=data{1,1};
        t=table(repmat(rule,n,1),repmat(group,n,1),template.curve,template.mV,common,cur,...
            'VariableNames',{'rule','group','curve','mV','paired','current'});
        ids=[ids;t]; %#ok<AGROW>
        for j=choices
            per=table;
            for k=1:3
                a=data{j,k}; o=O(O.job==a.job(1),:); assert(height(o)==1);
                c=a(common,:); both=nnz(common); eligible=nnz(cur);
                b=data{1,k}; calc=@(u) mean(u(common));
                savings=1-calc(a.updates)/calc(b.updates);
                row=table(rule,group,J(j),seed(k),n,nnz(a.ok),nnz(isfinite(a.Jrel)),both,eligible,...
                    mean(c.updates),savings,mean(c.Urel),median(c.Urel),mean(c.nrel),mean(a.Jrel(cur)),...
                    mean(a.updates),sum(a.NN),nnz(isfinite(c.neg)),nnz(c.neg>0),o.mean_n,o.mean_Q,...
                    median(a.D),median(c.rho),nnz(c.rho>=1),...
                    'VariableNames',{'rule','group','arch','seed','attempts','passed','currents','shared','J_shared',...
                    'updates','update_reduction','U_mean','U_median','n_mean','J_mean','attempt_updates','all_NN',...
                    'negative_checked','negative','test_density','test_charge','D_median','rho_median','rho_ge1'});
                if row.negative_checked<both, row.negative=NaN; end
                if ~deriv, row.rho_ge1=NaN; end
                per=[per;row]; %#ok<AGROW>
                if j~=1
                    deltaU=c.Urel-b.Urel(common); deltaJ=a.Jrel(cur)-b.Jrel(cur);
                    deltaK=c.updates-b.updates(common);
                    contrasts=[contrasts;table(rule,group,J(j),seed(k),both,eligible,...
                        nnz(deltaU<0),nnz(deltaJ<0),nnz(deltaK<0),nnz(deltaK==0),mean(deltaU),mean(deltaJ),...
                        mean(deltaK),'VariableNames',{'rule','group','arch','seed','shared','J_shared','better_U',...
                        'better_J','fewer_updates','equal_updates','mean_delta_U','mean_delta_J','mean_delta_updates'})]; %#ok<AGROW>
                end
            end
            rows=[rows;per]; %#ok<AGROW>
            v=per(1,["rule","group","arch","attempts","shared","J_shared"]);
            for field=["passed","updates","update_reduction","U_mean","J_mean","n_mean","test_density",...
                    "test_charge","attempt_updates","D_median","rho_median"]
                v.(field)=mean(per.(field));
                v.(field+"_min")=min(per.(field)); v.(field+"_max")=max(per.(field));
            end
            summary=[summary;v]; %#ok<AGROW>
        end
    end
end
assert(height(rows)==60 && height(ids)==6*n && height(summary)==20);
writetable(rows,fullfile(out,'seeds.csv')); writetable(ids,fullfile(out,'conditions.csv'));
writetable(summary,fullfile(out,'cohorts.csv')); writetable(contrasts,fullfile(out,'contrasts.csv'));
state=struct('text',fileread(which('cohorts25')),'report',report,'mode',mode,'time',datetime('now'));
save16(char(fullfile(out,'complete.mat')),state);
if trial, save16(char(fullfile(root,'trial.mat')),state); end
disp(summary(summary.group=="FNO_C_AC",["rule","arch","shared","J_shared","updates","U_mean","J_mean","update_reduction_min","update_reduction_max"]));
fprintf('COHORTS_COMPLETE %s %s\n',mode,out);
end
