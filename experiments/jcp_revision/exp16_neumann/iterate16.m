function a=iterate16(d,V,U,alpha,limit,level,predict)
% Pair the incident state with its own density, before applying the update.
neural=~isempty(predict);
hist=nan(limit+1,5); us=nan(d.J+1,limit+1); ns=us;
passed=false; status="budget"; audit=NaN; aq=NaN; calls=0;
for k=1:limit+1
    us(:,k)=U;
    if ~all(isfinite(U)) || max(abs(U))/d.ev>1.5 || abs(U(end)-U(1))>=real(d.E_max)
        status="out_of_domain"; break;
    end
    if neural
        n=predict(U);
    else
        n=rtd_density(d,U,V,level);
    end
    calls=calls+1;
    ns(:,k)=n;
    if ~isreal(n) || any(~isfinite(n)) || max(n)<=0 || any(n<0) || max(n)>1000*d.F0
        status="invalid_density"; break
    end
    [du,r,q]=rtd_step(d,U,n,"N");
    w=alpha; if k==1, w=1; end
    hist(k,:)=[k-1,r,q,w,U(1)];
    if r<1e-6 && abs(q)<1e-5
        passed=true; status="pass"; break;
    end
    if k<=limit, U=U-w*du; end
end
if passed && ~neural
    n3=rtd_density(d,U,V,3);
    [du3,audit,aq]=rtd_step(d,U,n3,"N");
    passed=audit<1e-6 && abs(aq)<1e-5 && norm(du-du3,inf)/(2*d.q)<1e-7;
    if passed, ns(:,k)=n3; else, status="audit_failed"; end
end
a=struct('V',V,'U',U,'us',us(:,1:k),'ns',ns(:,1:k),'hist',hist(1:k,:),...
    'status',status,'passed',passed,'r',hist(k,2),'net',hist(k,3),'audit',audit,...
    'auditNet',aq,'calls',calls,'updates',k-1,'level',level,'alpha',alpha,...
    'shift_meV',1000*norm(U-us(:,1),inf)/d.ev);
end
