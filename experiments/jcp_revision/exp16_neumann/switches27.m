function [B,D]=switches27(M)
% As in compare18, all crossings use one coarse TMM forward peak.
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
        assert(isequal(F.mV,flipud(R.mV)));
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
