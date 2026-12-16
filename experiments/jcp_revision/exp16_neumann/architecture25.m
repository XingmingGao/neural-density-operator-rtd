function out=architecture25(report,trial)
% Distinguish stopping coverage from errors on identical reference cases.
if nargin<2, trial=false; end
report=string(report);
info=load(fullfile(report,'report.mat'));
assert(info.mode=="final" && isempty(info.pending));
A=readtable(fullfile(report,'benchmarks.csv'),'TextType','string');
assert(height(A)==67*144);
p=config17; root=fullfile(p.root,'run03','architecture');
if ~trial
    stamp=load(fullfile(root,'trial.mat'));
    assert(stamp.report==report && isequal(stamp.text,fileread(which('architecture25'))));
end
mode="full"; n=144; if trial, mode="trial"; n=3; end
out=fullfile(root,mode+"_"+string(datetime('now','Format','yyyyMMdd_HHmmss_SSS')));
mkdir(out);
names=["FNO_50","UNet_50","MLP_49","DeepONet_46","C_50"];
S=table; W=table; extreme=table;
for rule=["half","aa_aitken"]
    T=A(A.rule==rule & A.job=="TMM" & A.method=="tmm",:);
    assert(height(T)==144 && all(T.ok)); T=T(1:n,:);
    P=false(n,numel(names)); J=P; data=cell(numel(names),1);
    for j=1:numel(names)
        Z=A(A.rule==rule & A.job==names(j) & A.method=="pure",:);
        assert(height(Z)==144); Z=Z(1:n,:);
        assert(isequal(Z(:,["curve","mV"]),T(:,["curve","mV"])));
        P(:,j)=logical(Z.pair); J(:,j)=isfinite(Z.Jrel);
        Z.Jref=T.J; Z.Jabs=abs(Z.J-T.J);
        assert(isequal(J(:,j),P(:,j) & T.mV>0 & T.current_ok & Z.current_ok));
        data{j}=Z;
        for field=["Urel","Jrel"]
            [~,k]=max(Z.(field));
            if isempty(k) || ~isfinite(Z.(field)(k)), continue; end
            q=Z(k,["rule","job","curve","mV","Urel","Jrel","J","Jref","left_gap_eV","r","net"]);
            q.metric=field;
            if rule=="aa_aitken"
                phase="variants"; if ismember(j,[1 5]), phase="core"; end
                f=load(fullfile(p.data,'mixed',phase,names(j)+"__aa_aitken__pure",sprintf('c%d_b%03d.mat',q.curve,q.mV)));
                endpoint=f.a.endpoint;
            else
                w=p.original; if j==3, w=p.data; end
                f=load(fullfile(w,'paths','coarse',names(j),"c"+q.curve,sprintf('b%03d.mat',q.mV)));
                endpoint=f.endpoint;
            end
            assert(endpoint.v(1)==0 && abs(endpoint.J-q.J)<1e-11*max(1,abs(q.J)));
            q.J_quadrature_gap=endpoint.current_gap;
            q.max_v_eV=max(abs(endpoint.v))/1.60218;
            extreme=[extreme;q]; %#ok<AGROW>
        end
    end
    for group=["all_four","UNet_FNO","MLP_FNO","DeepONet_FNO","C_FNO"]
        switch group
            case "all_four", cols=1:4;
            case "UNet_FNO", cols=[1 2];
            case "MLP_FNO", cols=[1 3];
            case "DeepONet_FNO", cols=[1 4];
            otherwise, cols=[1 5];
        end
        joint=~any(~P(:,cols),2); curr=~any(~J(:,cols),2);
        W=[W;table(repmat(rule,n,1),repmat(group,n,1),T.curve,T.mV,joint,curr,...
            'VariableNames',{'rule','group','curve','mV','common','current'})]; %#ok<AGROW>
        for j=cols
            a=data{j}; q=a(joint,:); r=a(curr,:);
            h=table(rule,group,names(j),nnz(P(:,j)),height(q),height(r),mean(q.Urel),median(q.Urel),...
                mean(q.Urel(q.mV>0)),mean(q.nrel),mean(r.Jrel),median(r.Jrel),mean(q.updates),...
                nnz(q.Urel>.01),nnz(q.Urel>.1),mean(q.left_gap_eV),...
                'VariableNames',{'rule','group','job','passed','shared','J_shared','U_mean','U_median',...
                'U_nonzero_mean','n_mean','J_mean','J_median','updates','U_above_1pct','U_above_10pct','left_mean_eV'});
            S=[S;h]; %#ok<AGROW>
        end
    end
end
writetable(W,fullfile(out,'conditions.csv')); writetable(S,fullfile(out,'summary.csv'));
writetable(extreme,fullfile(out,'extremes.csv'));
check=struct('text',fileread(which('architecture25')),'report',report,'time',datetime('now'));
save16(char(fullfile(out,'complete.mat')),check);
if trial, save16(char(fullfile(root,'trial.mat')),check); end
disp(S(S.group=="UNet_FNO" | S.group=="all_four",["rule","group","job","passed","shared","U_mean","U_median","U_nonzero_mean","J_median"]));
fprintf('ARCHITECTURES_CHECKED %s %s\n',mode,out);
end
