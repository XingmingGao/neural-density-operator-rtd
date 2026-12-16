function rows=solve_path16(p,j,window,job,model,st,smoke)
[b,take]=schedule16(p,j,window);
if smoke, b=b(1:3); take=true(size(b)); end
tag="coarse";
if window, tag="fine"; end
if smoke, tag="trial"; end
folder=fullfile(p.data,'paths',tag,job,sprintf('c%d',j-1));
if ~isfolder(folder), mkdir(folder); end
d=rtd_device(p.ef(j)); prev=zeros(size(d.x)); m=0;
rows=table;
isT=job=="TMM";
if isT
    rtd_density(d,prev,0,2);
else
    call16(model,features16(d,prev,0,st),st);
end
for i=1:numel(b)
    V=b(i)/1000;
    f=char(fullfile(folder,sprintf('b%03d.mat',b(i))));
    if isfile(f) && ~smoke
        r=load(f);
        assert(r.ef==d.E_f && r.V==V && r.from==m && r.job==job);
    else
        enter=prev-(b(i)-m)/1000*d.q*d.ramp;
        if isT
            predictor=@(U) rtd_density(d,U,V,2);
        else
            predictor=@(U) forward(model,d,U,V,st);
        end
        timer=tic;
        a=iterate16(d,V,enter,.5,201,2,predictor);
        elapsed=toc(timer);
        if isT && a.passed
            n3=rtd_density(d,a.U,V,3);
            [du3,a.audit,a.auditNet]=rtd_step(d,a.U,n3,"N");
            du=rtd_step(d,a.U,a.ns(:,end),"N");
            a.passed=a.audit<1e-6 && abs(a.auditNet)<1e-5 && norm(du-du3,inf)/(2*d.q)<1e-7;
            if ~a.passed, a.status="audit_failed"; end
        end
        e=[]; neg=NaN; gap=norm(a.U-enter,inf)/d.ev*1000;
        if a.passed
            e=endpoint16(d,a.U,V);
            if ~isT
                [~,raw]=call16(model,features16(d,a.U,V,st),st);
                neg=nnz(raw<0);
            end
        end
        r=struct('job',job,'V',V,'ef',d.E_f,'from',m,'a',a,'endpoint',e,...
            'neg',neg,'ms',elapsed*1000,'move',gap);
        save16(f,r);
    end
    a=r.a;
    J=NaN; iok=false; v0=NaN; drop=NaN;
    if a.passed
        prev=a.U; m=b(i); J=r.endpoint.J;
        iok=r.endpoint.current_ok; v0=a.U(1)/d.ev; drop=-r.endpoint.v(end)/d.ev;
    end
    % No failed state is used as a reference or as the next initial guess.
    if take(i)
        group="baseline";
        if j==5, group="low_Ef"; elseif j==6, group="high_Ef";
        elseif b(i)>400, group="high_bias"; elseif b(i)>350, group="extended_bias"; end
        if window, group="window"; end
        row=table(job,j-1,d.E_f/d.ev,b(i),group,r.from,a.status,a.passed,a.r,a.net,...
            a.audit,a.auditNet,a.updates,a.calls,r.ms,r.move,b(i)>0 && r.move>50,...
            v0,drop,J,iok,r.neg,'VariableNames',{'job','curve','ef_eV','mV','stratum',...
            'previous_mV','status','converged','residual_V','net','audit_V','auditNet','updates',...
            'iterations','solve_ms','shift_meV','flag_shift','left_eV','drop_V','J','current_ok','negative_nodes'});
        rows=[rows;row]; %#ok<AGROW>
    end
    if ~a.passed || mod(b(i),50)==0
        fprintf('%s %s c%d %d mV: %s, r %.3g q %.3g J %.6g\n',job,tag,j-1,b(i),a.status,a.r,a.net,J);
    end
end
end

function n=forward(model,d,U,V,st)
n=call16(model,features16(d,U,V,st),st).';
end
