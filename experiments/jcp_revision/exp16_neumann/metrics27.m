function out=metrics27(post)
% Rebuild the article's current populations from flux-normalized endpoints.
% Keep potential comparisons independent of the two-grid current check.
p=config17;
z=load(fullfile(post,'complete.mat')); M=z.M;
raw=load(fullfile(post,'input_states.mat'),'U','M');
assert(isequaln(raw.M,M(:,raw.M.Properties.VariableNames)));
V=raw.U-raw.U(1,:); M.row=(1:height(M))';
assert(all(M.current_ok==(M.has_state & M.current_gap<1e-4 & (M.mV==0 | M.J>0))));
out=fullfile(post,"tables_"+string(datetime('now','Format','yyyyMMdd_HHmmss_SSS')));
assert(~isfolder(out)); mkdir(out);
pick=@(b,j) sortrows(M(M.block==b & M.job==j,:),["curve","mV","K"]);
T=pick("aa_aitken","TMM"); H=pick("half","TMM");
assert(height(T)==144 && height(H)==144 && all(T.has_state & H.has_state));
a=["MLP_49","UNet_50","DeepONet_46","FNO_50"];
six=["FNO_50","FNO_1","FNO_2","C_50","C_1","C_2"];
abl=["FNO_50","A_50","B_50","C_50","AC_50"];
S=table; Q=table;
sets=["architecture","unet_fno","aggregation","half_seeds","aa_seeds","ablation","fixed"];
for g=sets
    block="aa_aitken"; ref=T; count=144;
    switch g
        case "architecture", jobs=a;
        case "unet_fno", jobs=["UNet_50","FNO_50"];
        case "aggregation"
            jobs="FNO_50"+["","_control","_augmented","_weighted","_near"];
            ref=H; block="aggregation";
        case "half_seeds", jobs=six; ref=H; block="half";
        case "aa_seeds", jobs=six;
        case "ablation", jobs=abl;
        case "fixed"
            block="fixed"; jobs=["FNO_50","C_50"]; count=576;
            ref=ref(repelem(1:144,4),:);
    end
    items=cell(1,numel(jobs)); u=ref.has_state; j=u & ref.current_ok & ref.mV>0;
    for k=1:numel(jobs)
        b=block;
        if g=="aggregation" && k==1, b="half"; end
        x=pick(b,jobs(k));
        assert(height(x)==count && isequal(x.curve,ref.curve) && isequal(x.mV,ref.mV));
        if g=="fixed", assert(isequal(x.K,repmat((0:3)',144,1))); end
        u=u & x.has_state; j=j & x.current_ok;
        items{k}=x;
    end
    if g=="fixed"
        u=repelem(all(reshape(u,4,[]),1)',4);
        j=repelem(all(reshape(j,4,[]),1)',4);
    end
    for k=1:numel(jobs)
        x=items{k}; job=jobs(k);
        v=relative(V,x,ref);
        EJ=abs(x.J(j)./ref.J(j)-1);
        assert(nnz(j)<=nnz(u) && all(isfinite(EJ)));
        q=x(:,["job","curve","mV","K","J","current_ok","current_gap","right_eV","strict"]);
        q.group=repmat(g,height(q),1); q.common=u; q.usable=j;
        q.Urel=v; q.Jref=ref.J; q.Jrel=nan(height(q),1); q.Jrel(j)=EJ;
        Q=[Q;q]; %#ok<AGROW>
        for K=unique(x.K)'
            w=x.K==K; m=u & w; n=j & w;
            S=[S;table(g,job,K,nnz(w & x.has_state),nnz(w & x.strict),nnz(m),nnz(n),...
                mean(v(m)),median(v(m)),mean(q.Jrel(n)),median(q.Jrel(n)),max(q.Jrel(n)),...
                nnz(w & x.has_state & x.mV>0 & ~x.current_ok),...
                'VariableNames',{'group','job','K','states','strict','U_pairs','J_pairs',...
                'U_mean','U_med','J_mean','J_med','J_max','J_failed'})]; %#ok<AGROW>
        end
    end
end
assert(isequal(unique(S.U_pairs(S.group=="half_seeds")),119) && ...
    isequal(unique(S.U_pairs(S.group=="aa_seeds")),143));
writetable(S,fullfile(out,'groups.csv')); writetable(Q,fullfile(out,'pairs.csv'));
A=table;
for g=["half_seeds","aa_seeds"]
    for arch=["FNO","C"]
        s=S(S.group==g & startsWith(S.job,arch+"_"),:);
        assert(height(s)==3 && numel(unique(s.J_pairs))==1);
        A=[A;table(g,arch,s.U_pairs(1),s.J_pairs(1),mean(s.U_mean),mean(s.J_mean),min(s.J_mean),max(s.J_mean),...
            'VariableNames',{'group','arch','U_pairs','J_pairs','U_mean','J_mean','J_min_seed','J_max_seed'})]; %#ok<AGROW>
    end
end
writetable(A,fullfile(out,'seed_means.csv'));

% Restore continuation order and parent voltages from the original paths.
turn=readtable(fullfile(p.root,'run03','turn','full','points.csv'),'TextType','string');
x=M(ismember(M.block,["coarse_forward","coarse_reverse","fine_forward","fine_reverse"]),:);
assert(isequal(x.job,turn.job) && isequal(x.curve,turn.curve) && isequal(x.mV,turn.mV) && ...
    isequal(x.block,turn.part) && all(x.has_state==turn.ok));
turn=turn(:,["job","curve","part","mV","previous_mV","status"]);
turn.ok=x.has_state; turn.J=x.J; turn.current_ok=x.current_ok; turn.current_gap=x.current_gap;
[B,D]=switches27(turn);
writetable(turn,fullfile(out,'turn.csv')); writetable(B,fullfile(out,'switches.csv'));
writetable(D,fullfile(out,'crossings.csv'));

% Standard and corrected continuations are two distinct reference paths.
r=pick("ood","TMM"); assert(height(r)==112 && nnz(r.has_state)==107);
stratum=repmat("extension",height(r),1);
stratum(r.curve<=3 & r.mV>400)="extrapolation";
stratum(r.curve==4)="low_Ef"; stratum(r.curve==5)="high_Ef";
cor=pick("corrected","TMM"); assert(height(cor)==107 && all(cor.has_state));
[found,loc]=ismember(r(:,["curve","mV"]),cor(:,["curve","mV"]));
assert(isequal(found,(r.curve==0 & r.mV>=385) | (r.curve==4 & r.mV>=310)));
use=r.current_ok & r.mV>0; useCorr=false(height(r),1);
useCorr(found)=cor.current_ok(loc(found)); list=["TMM","FNO_50","C_50"];
for job=list
    x=pick("ood",job);
    assert(isequal(r(:,["curve","mV"]),x(:,["curve","mV"])));
    if job~="TMM"
        assert(all(x.has_state));
        use=use & x.current_ok; useCorr=useCorr & x.current_ok;
    end
end
O=table; G=table;
for job=list
    x=pick("ood",job); x.stratum=stratum; x.ok=x.has_state;
    x.Urel=relative(V,x,r); x.Jrel=nan(height(x),1);
    x.Jrel(use)=abs(x.J(use)./r.J(use)-1);
    x.corrected_J=nan(height(x),1); x.corrected_Jrel=x.corrected_J;
    x.corrected_J(useCorr)=cor.J(loc(useCorr));
    y=useCorr & x.current_ok;
    x.corrected_Jrel(y)=abs(x.J(y)./x.corrected_J(y)-1);
    O=[O;x(:,["job","curve","mV","stratum","ok","J","current_ok","current_gap","Urel",...
        "Jrel","corrected_J","corrected_Jrel"])]; %#ok<AGROW>
    for group=unique(stratum,'stable')'
        w=stratum==group; n=w & use; m=w & r.has_state; h=w & y;
        G=[G;table(job,group,nnz(w & x.ok),nnz(m),nnz(n),median(x.Urel(m)),mean(x.Jrel(n)),...
            nnz(h),mean(x.corrected_Jrel(h)),...
            'VariableNames',{'job','stratum','passed','U_pairs','J_pairs','U_med','J_mean','alt_pairs','alt_mean'})]; %#ok<AGROW>
    end
end
writetable(O,fullfile(out,'ood.csv')); writetable(G,fullfile(out,'ood_groups.csv'));
ref=pick("reference380","TMM"); assert(height(ref)==1);
C=M(startsWith(M.block,"case380_"),:); C.Jref=repmat(ref.J,height(C),1);
C.Urel=relative(V,C,ref(ones(height(C),1),:)); C.Jrel=nan(height(C),1);
valid=C.current_ok & ref.current_ok;
C.Jrel(valid)=abs(C.J(valid)/ref.J-1);
writetable(C(:,["block","job","status","J","current_ok","current_gap","Jref","Urel","Jrel"]),fullfile(out,'case380.csv'));
writetable(M(M.has_state & ~M.current_ok,:),fullfile(out,'current_review.csv'));
diag=Q(Q.group=="unet_fno" & Q.curve==0 & Q.mV==120,:);
assert(all(diag.usable)); disp(diag(:,["job","Jref","J","Jrel","right_eV"])); disp(A);
disp(B(B.mesh=="fine",:));
fprintf('Reference380 ok=%d; corrected current checks %d/%d\n',ref.current_ok,nnz(cor.current_ok),height(cor));
save16(char(fullfile(out,'complete.mat')),struct('S',S,'A',A,'G',G,'B',B,'C',C,'time',datetime('now'),...
    'metrics',fileread(which('metrics27')),'switches',fileread(which('switches27'))));
fprintf('FLUX_TABLES_COMPLETE %s\n',out);
end

function u=relative(V,x,y)
ok=x.has_state & y.has_state;
u=nan(height(x),1); r=V(:,y.row(ok));
u(ok)=(vecnorm(V(:,x.row(ok))-r,2,1)./vecnorm(r,2,1)).';
assert(all(isfinite(u(ok))));
end
