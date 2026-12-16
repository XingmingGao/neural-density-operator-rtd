function out=compare18(kind,smoke)
% Group the three independent sweep protocols. Never interpolate missing currents.
if nargin<2, smoke=false; end
p=config17; kind=string(kind); set="full";
if smoke, set="trial"; end
folder=fullfile(p.root,'run03',kind,set);
s=load(fullfile(folder,'complete.mat'));
assert(s.smoke==smoke && s.kind==kind);
M=s.M;
tab=readtable(fullfile(folder,'points.csv'),'TextType','string');
assert(isequal(M(:,["job","curve","part","mV","status"]),tab(:,["job","curve","part","mV","status"])));
assert(all(M.ok==tab.ok & M.current_ok==tab.current_ok & M.ok==(M.status=="pass")));
assert(all(M.residual(M.ok)<1e-6 & abs(M.net(M.ok))<1e-5));
out=fullfile(folder,"tables_"+string(datetime('now','Format','yyyyMMdd_HHmmss_SSS')));
assert(~isfolder(out)); mkdir(out); disp(out);
if kind=="turn"
    [B,D]=switches(M,smoke);
    writetable(B,fullfile(out,'switches.csv'));
    writetable(D,fullfile(out,'all_crossings.csv'));
    disp(B(B.threshold==.5,:));
    return
end
assert(ismember(kind,["grid","ood"]));
R=M(M.job=="TMM",:);
Z=table; G=table; peaks=table;
for job=unique(M.job,'stable')'
    T=M(M.job==job,:);
    assert(isequal(T(:,["curve","mV","dx_nm"]),R(:,["curve","mV","dx_nm"])));
    T.paired=T.ok & R.ok;
    T.stratum=repmat("benchmark",height(T),1);
    if kind=="ood"
        T.stratum(T.curve<=3 & T.mV<=400)="extension";
        T.stratum(T.curve<=3 & T.mV>400)="extrapolation";
        T.stratum(T.curve==4)="low_Ef"; T.stratum(T.curve==5)="high_Ef";
    end
    T.ref_J=R.J;
    for name=["Urel","nrel","left_gap_eV","Jrel","coarse_Jrel","corrected_J","corrected_Urel","corrected_Jrel"]
        T.(name)=nan(height(T),1);
    end
    for i=1:height(T)
        c=T.curve(i); b=T.mV(i);
        a=state(folder,T(i,:));
        r=state(folder,R(i,:));
        if T.paired(i)
            T.Urel(i)=gap(a.endpoint.v,r.endpoint.v);
            T.nrel(i)=gap(a.n,r.n);
            T.left_gap_eV(i)=abs(a.U(1)-r.U(1))/1.60218;
            if T.current_ok(i) && R.current_ok(i) && b>0
                T.Jrel(i)=abs(a.endpoint.J/r.endpoint.J-1);
            end
        end
        if kind=="grid" && job=="TMM" && T.current_ok(i) && b>0
            f=load(fullfile(p.original,'paths','coarse','TMM',"c"+c,sprintf('b%03d.mat',b)),'endpoint');
            if ~isempty(f.endpoint) && f.endpoint.current_ok
                T.coarse_Jrel(i)=abs(f.endpoint.J/a.endpoint.J-1);
            end
        end
        if kind=="ood" && ((c==0 && b>=385) || (c==4 && b>=310))
            f=load(fullfile(p.original,'corrected',"c"+c,sprintf('b%03d.mat',b)));
            assert(f.ok && f.e.V==b/1000 && f.e.v(1)==0 && f.e.J>0);
            T.corrected_J(i)=f.e.J;
            if a.ok
                T.corrected_Urel(i)=gap(a.endpoint.v,f.e.v);
                if T.current_ok(i) && f.e.current_ok, T.corrected_Jrel(i)=abs(a.endpoint.J/f.e.J-1); end
            end
        end
    end
    Z=[Z;T]; %#ok<AGROW>
    groups=unique(T.stratum,'stable')';
    if kind=="ood", groups=[groups,"all"]; end
    for g=groups
        Q=T(T.stratum==g | g=="all",:);
        assert(all(isfinite(Q.Urel(Q.paired)+Q.nrel(Q.paired))));
        G=[G;table(job,g,height(Q),nnz(Q.ok),nnz(Q.paired),nnz(isfinite(Q.Jrel)),...
            mean(Q.Urel,'omitnan'),median(Q.Urel,'omitnan'),mean(Q.nrel,'omitnan'),mean(Q.Jrel,'omitnan'),...
            mean(Q.updates(Q.paired)),mean(Q.NN(Q.paired)+Q.TMM(Q.paired)),...
            mean(Q.coarse_Jrel,'omitnan'),max(Q.coarse_Jrel,[],'omitnan'),...
            nnz(isfinite(Q.corrected_Jrel)),mean(Q.corrected_Jrel,'omitnan'),...
            'VariableNames',{'job','stratum','attempts','passed','paired','J_paired','U_mean','U_median',...
            'n_mean','J_mean','updates','calls','mesh_J_mean','mesh_J_max','corrected_pairs','corrected_J_mean'})]; %#ok<AGROW>
    end
    if ~smoke
        for c=unique(T.curve)'
            x=T(T.curve==c,["job","mV","J","current_ok"]);
            if kind=="ood" && c<=3
                method="pure"; if job=="TMM", method="tmm"; end
                y=readtable(fullfile(p.data,'mixed','core',job+"__aa_aitken__"+method,'attempts.csv'),'TextType','string');
                x=[y(y.curve==c,["job","mV","J","current_ok"]);x];
            end
            assert(all(diff(x.mV)==10) && x.mV(1)==0);
            valid=x.current_ok & x.mV>0;
            ix=find(valid); peak=NaN; valley=NaN; jp=NaN; jv=NaN; bracketed=false;
            if ~isempty(ix)
                [jp,h]=max(x.J(ix)); u=ix(h); peak=x.mV(u);
                [jv,v]=min(x.J(ix(h:end))); v=ix(h+v-1); valley=x.mV(v);
                bracketed=u>2 && v>u && v<height(x) && all(valid([u-1,u+1,v-1,v+1]));
            end
            peaks=[peaks;table(job,c,nnz(valid),peak,jp,valley,jv,jp/jv,bracketed,all(valid(2:end)),...
                'VariableNames',{'job','curve','valid','peak_mV','peak_J','valley_mV','valley_J','PVCR',...
                'interior_bracketed','complete_positive'})]; %#ok<AGROW>
        end
    end
end
writetable(Z,fullfile(out,'comparisons.csv'));
writetable(G,fullfile(out,'metrics.csv'));
if ~isempty(peaks), writetable(peaks,fullfile(out,'peaks.csv')); end
disp(G(:,1:11));
end

function a=state(folder,t)
path=fullfile(folder,t.job,"c"+t.curve,t.part+sprintf('_b%03d.mat',t.mV));
s=load(path); a=s.a;
assert(s.job==t.job && a.V==t.mV/1000 && a.status==t.status && a.ok==t.ok);
assert(a.updates==t.updates && a.TMM==t.TMM && a.NN==t.NN && a.from==t.previous_mV);
assert(numel(a.U)==135/t.dx_nm+1);
if a.ok
    assert(isequal(a.U-a.U(1),a.endpoint.v) && a.endpoint.J==t.J && a.endpoint.current_ok==t.current_ok);
end
end

function y=gap(v,w)
assert(norm(w)>1e-14); y=norm(v-w)/norm(w);
end

function [B,D]=switches(M,smoke)
q=M(M.part=="coarse_forward" & M.job=="TMM",:);
assert(height(q)==36 && all(q.current_ok));
jp=max(q.J(q.mV>0));
B=table; D=table;
for job=unique(M.job,'stable')'
    for mesh=["coarse","fine"]
        F=M(M.job==job & M.part==mesh+"_forward",:);
        R=M(M.job==job & M.part==mesh+"_reverse",:);
        step=1; if mesh=="coarse", step=10; end
        assert(all(diff(F.mV)==step) && all(diff(R.mV)==-step));
        assert(F.mV(end)==R.mV(1) && F.J(end)==R.J(1) && F.ok(end));
        if ~smoke, assert(isequal(F.mV,flipud(R.mV))); end
        for level=[.4 .5 .6]
            [dn,X]=crossings(F,level*jp,-1);
            [up,Y]=crossings(R,level*jp,1);
            for j=1:2
                E=X; if j==2, E=Y; end
                for k=1:height(E)
                    D=[D;table(job,mesh,level,E.part(k),E.mV(k),E.next_mV(k),E.J(k),E.next_J(k),...
                        'VariableNames',{'job','mesh','threshold','direction','from_mV','to_mV','J_start','J_end'})]; %#ok<AGROW>
                end
            end
            % No subgrid inference. Incomplete paths retain local brackets, flagged.
            width=dn-up;
            B=[B;table(job,mesh,level,jp,nnz(F.current_ok),nnz(R.current_ok),height(X),height(Y),...
                dn,up,width,width-step,width+step,all(F.current_ok) && all(R.current_ok),...
                'VariableNames',{'job','mesh','threshold','reference_peak','Nf','Nr','drops','rises',...
                'f_mid_mV','r_mid_mV','width_mV','min_mV','max_mV','complete'})]; %#ok<AGROW>
        end
    end
end
end

function [mid,X]=crossings(T,cut,orientation)
ok=T.current_ok & T.ok;
c=T.J>=cut;
ix=find(ok(1:end-1) & ok(2:end) & diff(double(c))==orientation);
X=T(ix,:); X.next_mV=T.mV(ix+1); X.next_J=T.J(ix+1);
mid=NaN;
if numel(ix)==1 && T.previous_mV(ix+1)==T.mV(ix)
    mid=mean(T.mV([ix ix+1]));
end
end
